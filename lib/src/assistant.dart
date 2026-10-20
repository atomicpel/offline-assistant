import 'dart:async';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import 'app_log.dart';
import 'llm/llm_engine.dart';
import 'native_api.dart';
import 'settings.dart';
import 'smoke_test.dart';
import 'speech/speech_output.dart';
import 'speech/stt_engine.dart';
import 'speech/text_tools.dart';
import 'speech/tts_engine.dart';

enum AssistantState { starting, idle, listening, recognizing, thinking, speaking }

class ChatEntry {
  ChatEntry(this.role, this.text, {this.streaming = false});

  final String role; // user | assistant | info
  String text;
  bool streaming;
  String? meta;
}

/// Ties everything together: microphone -> speech recognition -> language
/// model -> speech synthesis.
class Assistant extends ChangeNotifier with WidgetsBindingObserver {
  Assistant();

  final NativeApi native = NativeApi.instance;
  final LlmEngine llm = LlmEngine();
  final SttEngine stt = SttEngine();
  final PiperTts piper = PiperTts();
  late final SpeechOutput speech = SpeechOutput(native, piper);

  AppSettings? _settings;
  AppSettings get settings => _settings!;
  bool get settingsLoaded => _settings != null;

  Map<String, dynamic> device = const {};
  String? modelsDir;

  AssistantState state = AssistantState.starting;
  String status = 'Запуск…';
  double? assetProgress;
  bool sttReady = false;
  bool ttsReady = false;
  bool systemTtsReady = false;
  String? sttError;
  String? ttsError;
  String? llmError;
  String? setupError;
  bool micGranted = false;
  bool heardSpeech = false;
  bool usingBluetoothMic = false;

  final List<ChatEntry> entries = [];
  final List<ChatMessage> _history = [];
  DateTime _lastInteraction = DateTime.now();

  Future<void>? _modelLoad;
  Timer? _progressTimer;
  Timer? _noSpeechTimer;
  Timer? _maxTimer;
  bool _listening = false;
  bool _flushing = false;
  final List<String> _phrases = [];
  int _turn = 0;

  bool get llmReady => llm.isLoaded;
  bool get llmLoading => llm.isLoading;
  double get llmLoadProgress => llm.loadProgress;
  bool get busy => state == AssistantState.thinking || state == AssistantState.speaking;

  int get threadCount {
    if (settingsLoaded && settings.threads > 0) return settings.threads;
    final cpus = (device['cpus'] as int?) ?? Platform.numberOfProcessors;
    if (cpus >= 6) return 4;
    if (cpus >= 4) return 3;
    return cpus > 1 ? cpus - 1 : 1;
  }

  // -------------------------------------------------------------------------
  // Start-up
  // -------------------------------------------------------------------------

  Future<void> init() async {
    try {
      device = await native.getInfo();
      _settings = await AppSettings.load(device['filesDir'] as String);
    } catch (e) {
      setupError = 'Ошибка запуска: $e';
      logMsg(setupError!);
      notifyListeners();
      return;
    }
    logMsg('Устройство: ${device['device']}, Android API ${device['sdk']}, '
        'ядер ${device['cpus']}, ОЗУ ${device['totalRamMb']} МБ (свободно ${device['availRamMb']} МБ)');

    _configureSpeech();
    WidgetsBinding.instance.addObserver(this);
    native.events.listen(_onNativeEvent);
    native.audio.listen(_onAudio);
    stt.events.listen(_onStt);
    micGranted = await native.hasMicPermission();
    status = 'Подготовка моделей речи…';
    notifyListeners();

    unawaited(_logBackends());

    // A model chosen earlier starts loading right away, in parallel with the rest.
    if (settings.modelUri != null) unawaited(loadModel());

    try {
      modelsDir = await native.prepareAssets();
    } catch (e) {
      setupError = 'Не удалось подготовить модели речи: ${_message(e)}';
      logMsg(setupError!);
    }
    assetProgress = null;
    notifyListeners();

    final dir = modelsDir;
    if (dir != null) await Future.wait([_initStt(dir), _initPiper(dir)]);
    if (settings.voice == 'system') await initSystemVoice();

    state = AssistantState.idle;
    status = _idleStatus();
    notifyListeners();

    final trigger = await native.takeTrigger();
    if (trigger == null) return;
    if (trigger['type'] == 'smoke') {
      unawaited(runSmokeTest(this, trigger));
    } else {
      _onTrigger(trigger);
    }
  }

  Future<void> _logBackends() async {
    try {
      logMsg('llama.cpp: ${await llm.probe(device['nativeLibDir'] as String)}');
    } catch (e) {
      logMsg('llama.cpp: ${_message(e)}');
    }
  }

  Future<void> _initStt(String dir) async {
    try {
      await stt.init(dir);
      sttReady = true;
      logMsg('Распознавание речи готово');
    } catch (e) {
      sttError = _message(e);
      logMsg('Распознавание речи: $sttError');
    }
  }

  Future<void> _initPiper(String dir) async {
    try {
      await piper.init(dir);
      ttsReady = true;
      logMsg('Голос Piper готов (${piper.sampleRate} Гц)');
    } catch (e) {
      ttsError = _message(e);
      logMsg('Синтез речи: $ttsError');
    }
  }

  Future<void> initSystemVoice() async {
    final (ok, message) = await native.ttsInit();
    systemTtsReady = ok;
    logMsg(ok ? 'Системный синтезатор: $message' : message);
    if (!ok && settings.voice == 'system') {
      ttsError = '$message. Пока используется встроенный голос.';
    }
    _configureSpeech();
    notifyListeners();
  }

  /// System voice only if it initialized; otherwise the built-in Piper voice.
  void _configureSpeech() {
    speech
      ..useSystemVoice = settings.voice == 'system' && systemTtsReady
      ..rate = settings.speechRate;
  }

  Future<void> requestMicrophone() async {
    micGranted = await native.requestMicPermission();
    if (!micGranted) await native.openAppSettings();
    notifyListeners();
  }

  String _idleStatus() {
    if (setupError != null) return setupError!;
    if (sttError != null) return 'Распознавание речи не работает';
    if (settings.modelUri == null) return 'Выберите файл модели в настройках';
    if (llm.isLoading) return 'Загружаю модель…';
    if (!llm.isLoaded && llmError != null) return 'Модель не загружена';
    return 'Нажмите на микрофон или кнопку гарнитуры';
  }

  // -------------------------------------------------------------------------
  // Language model
  // -------------------------------------------------------------------------

  Future<void> pickModel() async {
    final r = await native.pickModel();
    if (r == null) return;
    final name = (r['name'] as String?) ?? '';
    final lower = name.toLowerCase();
    if (lower.contains('mmproj')) {
      llmError = 'Это вспомогательный файл «зрения» (mmproj). Выберите основной файл модели.';
      notifyListeners();
      return;
    }
    if (!lower.endsWith('.gguf')) {
      llmError = 'Нужен файл модели в формате .gguf';
      notifyListeners();
      return;
    }
    settings
      ..modelUri = r['uri'] as String
      ..modelName = name
      ..modelSize = (r['size'] as int?) ?? -1;
    await settings.save();
    logMsg('Выбрана модель $name');
    await loadModel();
  }

  Future<void> loadModel() async {
    final current = _modelLoad;
    if (current != null) await current;
    final f = _loadModel();
    _modelLoad = f;
    try {
      await f;
    } finally {
      if (identical(_modelLoad, f)) _modelLoad = null;
    }
  }

  Future<void> _loadModel() async {
    final uri = settings.modelUri;
    if (uri == null) return;
    await _stopOutput();
    llmError = null;
    _history.clear();
    await llm.unload();
    _progressTimer?.cancel();
    _progressTimer = Timer.periodic(const Duration(milliseconds: 400), (_) => notifyListeners());
    if (state == AssistantState.idle) status = 'Загружаю модель…';
    notifyListeners();
    final sw = Stopwatch()..start();
    try {
      final fd = await native.openModelFd(uri);
      final info = await llm.load(
        fd: fd,
        contextSize: settings.contextSize,
        threads: threadCount,
        backendDir: device['nativeLibDir'] as String,
      );
      logMsg('Модель загружена за ${(sw.elapsedMilliseconds / 1000).toStringAsFixed(1)} с: $info');
    } catch (e) {
      llmError = _message(e);
      logMsg('Ошибка загрузки модели: $llmError');
    } finally {
      _progressTimer?.cancel();
      _progressTimer = null;
      if (state == AssistantState.idle) status = _idleStatus();
      notifyListeners();
    }
  }

  // -------------------------------------------------------------------------
  // Events
  // -------------------------------------------------------------------------

  void _onNativeEvent(Map<String, dynamic> e) {
    switch (e['type']) {
      case 'trigger':
        _onTrigger(e);
      case 'assets':
        final total = (e['total'] as int?) ?? 0;
        assetProgress = total > 0 ? ((e['done'] as int?) ?? 0) / total : null;
        notifyListeners();
      case 'captureError':
        logMsg('Микрофон: ${e['message']}');
        if (_listening) _endListening(cancelled: true);
    }
  }

  void _onTrigger(Map<String, dynamic> t) {
    logMsg('Вызов: ${t['action']}');
    if (state == AssistantState.starting) {
      // models are still loading; start as soon as speech recognition is ready
      _waitReadyThen(() => _onTrigger(t));
      return;
    }
    final query = (t['query'] as String?)?.trim() ?? '';
    if (query.isNotEmpty) {
      ask(query, spoken: true);
    } else if (_listening) {
      finishListening();
    } else {
      startListening();
    }
  }

  void _waitReadyThen(VoidCallback action) {
    void check() {
      if (state != AssistantState.starting) {
        removeListener(check);
        action();
      }
    }

    addListener(check);
  }

  void _onAudio(Uint8List pcm) {
    if (_listening) stt.feed(pcm);
  }

  void _onStt(SttEvent e) {
    switch (e) {
      case SttSpeechStarted():
        if (!_listening) return;
        heardSpeech = true;
        _noSpeechTimer?.cancel();
        status = 'Слушаю…';
        notifyListeners();
      case SttPhrase(text: final phrase):
        final t = phrase.trim();
        if (!_isMeaningful(t)) {
          // Noise, cough, click: keep listening, but don't wait forever.
          if (_listening && !_flushing) _restartNoSpeechTimer();
          return;
        }
        if (_flushing) {
          _phrases.add(t);
        } else if (_listening) {
          _endListening(text: t);
        }
      case SttFlushed():
        if (!_flushing) return;
        _flushing = false;
        final joined = _phrases.join(' ').trim();
        _phrases.clear();
        if (joined.isEmpty) {
          _toIdle(heardSpeech ? 'Не удалось разобрать фразу' : 'Ничего не услышал');
        } else {
          ask(joined, spoken: true);
        }
    }
  }

  static final _letters = RegExp(r'[\p{L}\p{N}]', unicode: true);

  bool _isMeaningful(String t) => _letters.allMatches(t).length >= 2;

  // -------------------------------------------------------------------------
  // Listening
  // -------------------------------------------------------------------------

  /// Mic button: start listening, or finish the phrase, or stop the answer.
  Future<void> micPressed() async {
    switch (state) {
      case AssistantState.listening:
        await finishListening();
      case AssistantState.thinking:
      case AssistantState.speaking:
      case AssistantState.recognizing:
        await stopAll();
      case AssistantState.idle:
      case AssistantState.starting:
        await startListening();
    }
  }

  Future<void> startListening() async {
    final turn = ++_turn;
    await _stopOutput();
    if (!sttReady) {
      status = sttError ?? 'Распознавание речи ещё загружается…';
      notifyListeners();
      return;
    }
    if (!micGranted) {
      micGranted = await native.requestMicPermission();
      if (!micGranted) {
        _toIdle('Нет доступа к микрофону');
        return;
      }
    }
    if (turn != _turn) return;

    await native.setSessionActive(true);
    if (settings.beep) {
      await native.beep('start');
      await Future<void>.delayed(const Duration(milliseconds: 200));
    }
    if (turn != _turn) return;

    heardSpeech = false;
    _phrases.clear();
    _flushing = false;
    stt.begin(endSilence: settings.endSilence);
    try {
      usingBluetoothMic = await native.startCapture(preferBluetooth: settings.preferBluetooth);
    } catch (e) {
      _toIdle(_message(e));
      return;
    }
    if (turn != _turn) {
      await native.stopCapture();
      return;
    }
    _listening = true;
    state = AssistantState.listening;
    status = usingBluetoothMic ? 'Говорите (микрофон гарнитуры)…' : 'Говорите…';
    notifyListeners();

    _restartNoSpeechTimer();
    _maxTimer = Timer(const Duration(seconds: 40), () {
      if (_listening) finishListening();
    });
  }

  void _restartNoSpeechTimer() {
    _noSpeechTimer?.cancel();
    _noSpeechTimer = Timer(const Duration(seconds: 8), () {
      if (_listening) _endListening(cancelled: true);
    });
  }

  void _cancelTimers() {
    _noSpeechTimer?.cancel();
    _noSpeechTimer = null;
    _maxTimer?.cancel();
    _maxTimer = null;
  }

  Future<void> _endListening({bool cancelled = false, String? text}) async {
    if (!_listening) return;
    _listening = false;
    _cancelTimers();
    await native.stopCapture();
    if (cancelled || text == null) {
      if (settings.beep) unawaited(native.beep('end'));
      _toIdle(heardSpeech ? 'Не удалось разобрать фразу' : 'Ничего не услышал');
      return;
    }
    await ask(text, spoken: true);
  }

  /// Ends listening now and recognizes what has been said so far.
  Future<void> finishListening() async {
    if (!_listening) return;
    _listening = false;
    _cancelTimers();
    await native.stopCapture();
    state = AssistantState.recognizing;
    status = 'Распознаю…';
    notifyListeners();
    _phrases.clear();
    _flushing = true;
    stt.flush();
  }

  // -------------------------------------------------------------------------
  // Answering
  // -------------------------------------------------------------------------

  Future<void> ask(String question, {required bool spoken}) async {
    final turn = ++_turn;
    question = question.trim();
    if (question.isEmpty) return;
    await _stopOutput();
    if (turn != _turn) return;

    final now = DateTime.now();
    if (now.difference(_lastInteraction) > const Duration(minutes: 15) && _history.isNotEmpty) {
      _history.clear();
      entries.add(ChatEntry('info', 'Новый разговор'));
    }
    _lastInteraction = now;

    entries.add(ChatEntry('user', question));
    final speak = spoken || settings.speakTypedAnswers;
    notifyListeners();

    final local = _localAnswer(question);
    if (local != null) {
      if (local.isEmpty) {
        _toIdle(_idleStatus());
        return;
      }
      entries.add(ChatEntry('assistant', local));
      notifyListeners();
      await _say(local, speak, turn);
      _afterAnswer(spoken, turn);
      return;
    }

    if (!llm.isLoaded && _modelLoad != null) {
      state = AssistantState.thinking;
      status = 'Загружаю модель…';
      notifyListeners();
      await _modelLoad;
      if (turn != _turn) return;
    }
    if (!llm.isLoaded) {
      final msg = settings.modelUri == null
          ? 'Модель не выбрана. Откройте настройки и выберите файл модели.'
          : 'Модель не загрузилась. ${llmError ?? ''}'.trim();
      entries.add(ChatEntry('info', msg));
      notifyListeners();
      await _say(settings.modelUri == null ? 'Модель не выбрана.' : 'Модель не загрузилась.', speak, turn);
      _afterAnswer(false, turn);
      return;
    }

    final entry = ChatEntry('assistant', '', streaming: true);
    entries.add(entry);
    state = AssistantState.thinking;
    status = 'Думаю…';
    notifyListeners();
    await native.setSessionActive(true);

    if (speak) {
      _configureSpeech();
      await speech.begin();
    }

    final think = ThinkFilter();
    final chunker = SpeechChunker();
    final answer = StringBuffer();
    final sw = Stopwatch()..start();
    int? firstTokenMs;
    LlmStarted? started;
    LlmDone? done;

    void speakPieces(List<String> pieces) {
      if (!speak || turn != _turn) return;
      for (final p in pieces) {
        final clean = cleanForSpeech(p);
        if (clean.isNotEmpty) speech.add(clean);
      }
    }

    var messages = _buildMessages(question);
    for (var attempt = 0; attempt < 4; attempt++) {
      done = null;
      try {
        await for (final ev in llm.generate(
          messages,
          temperature: settings.temperature,
          maxTokens: settings.maxTokens,
        )) {
          switch (ev) {
            case LlmStarted():
              started = ev;
            case LlmToken(text: final piece):
              firstTokenMs ??= sw.elapsedMilliseconds;
              final visible = think.add(piece);
              if (visible.isNotEmpty) {
                answer.write(visible);
                entry.text = cleanForDisplay(answer.toString().trimLeft());
                if (state == AssistantState.thinking && turn == _turn) {
                  state = speak ? AssistantState.speaking : AssistantState.thinking;
                  status = speak ? 'Отвечаю…' : 'Пишу ответ…';
                }
                speakPieces(chunker.add(visible));
                notifyListeners();
              }
            case LlmDone():
              done = ev;
          }
        }
      } catch (e) {
        done = LlmDone(LlmStop.error, _message(e), -1);
      }
      // Conversation too long for the context: forget the oldest exchange and retry.
      if (done != null && done.code == -2 && _history.length >= 2) {
        _history.removeRange(0, 2);
        messages = _buildMessages(question);
        continue;
      }
      break;
    }

    final rest = think.flush();
    if (rest.isNotEmpty) {
      answer.write(rest);
      speakPieces(chunker.add(rest));
    }
    speakPieces(chunker.flush());

    final text = answer.toString().trim();
    final result = done;
    entry.streaming = false;
    if (result == null || result.stop == LlmStop.error || result.code < 0) {
      final err = result?.error.isNotEmpty == true ? result!.error : 'неизвестная ошибка';
      entry.text = text.isEmpty ? 'Ошибка: $err' : text;
      logMsg('Ошибка ответа: $err');
    } else {
      final shown = cleanForDisplay(text);
      entry.text = shown;
      if (result.stop == LlmStop.aborted) entry.text = shown.isEmpty ? '(остановлено)' : '$shown …';
      if (result.stop == LlmStop.maxTokens || result.stop == LlmStop.contextFull) entry.text = '$shown …';
    }
    if (text.isNotEmpty) {
      _history
        ..add(ChatMessage('user', question))
        ..add(ChatMessage('assistant', text));
      final keep = settings.historyTurns * 2;
      if (_history.length > keep) _history.removeRange(0, _history.length - keep);
    }

    final total = sw.elapsedMilliseconds;
    final s = started;
    entry.meta = [
      if (firstTokenMs != null) 'первые слова через ${(firstTokenMs / 1000).toStringAsFixed(1)} с',
      'всего ${(total / 1000).toStringAsFixed(1)} с',
      if (s != null) 'запрос ${s.promptTokens} ток. (из кэша ${s.reusedTokens})',
    ].join(' · ');
    logMsg('Ответ: ${entry.meta}');
    notifyListeners();

    if (speak && turn == _turn) {
      state = AssistantState.speaking;
      notifyListeners();
      await speech.finish();
    }
    _afterAnswer(spoken, turn);
  }

  List<ChatMessage> _buildMessages(String question) => [
        ChatMessage('system', '${settings.systemPrompt}\nСегодня ${dateForPrompt(DateTime.now())}.'),
        ..._history,
        ChatMessage('user', question),
      ];

  static final _punct = RegExp(r'[^\p{L}\p{N}\s]', unicode: true);
  static final _ws = RegExp(r'\s+');
  static final _stopCmd = RegExp(r'^(стоп|хватит|замолчи|отмена|тихо|всё|все)$');
  static final _timeCmd = RegExp(
      r'^(а |скажи |подскажи |скажи пожалуйста )?(который час|сколько (сейчас )?времени|сколько время|какое сейчас время)( сейчас)?( пожалуйста)?$');
  static final _dateCmd = RegExp(
      r'^(а |скажи |подскажи )?(какое (сегодня )?число( сегодня)?|какой сегодня день( недели)?|какая сегодня дата|какой день недели)( пожалуйста)?$');
  static final _resetCmd =
      RegExp(r'^(давай )?(новый разговор|начн[её]м сначала|забудь вс[её]|очисти историю)$');

  String? _localAnswer(String question) {
    final t = question.toLowerCase().replaceAll(_punct, ' ').replaceAll(_ws, ' ').trim();
    if (_stopCmd.hasMatch(t)) return '';
    if (_timeCmd.hasMatch(t)) return timeInWords(DateTime.now());
    if (_dateCmd.hasMatch(t)) return dateInWords(DateTime.now());
    if (_resetCmd.hasMatch(t)) {
      _history.clear();
      return 'Хорошо, начинаем новый разговор.';
    }
    return null;
  }

  Future<void> _say(String text, bool speak, int turn) async {
    if (!speak || turn != _turn) return;
    _configureSpeech();
    state = AssistantState.speaking;
    notifyListeners();
    await speech.say(cleanForSpeech(text));
  }

  void _afterAnswer(bool spoken, int turn) {
    if (turn != _turn) return;
    if (spoken && settings.followUp && sttReady) {
      state = AssistantState.idle;
      unawaited(startListening());
      return;
    }
    _toIdle(_idleStatus());
  }

  void _toIdle(String message) {
    state = AssistantState.idle;
    status = message;
    notifyListeners();
    unawaited(native.setSessionActive(false));
  }

  /// Stops listening, thinking and speaking.
  Future<void> stopAll() async {
    _turn++;
    if (_listening) {
      _listening = false;
      _cancelTimers();
      await native.stopCapture();
    }
    _flushing = false;
    await _stopOutput();
    _toIdle(_idleStatus());
  }

  Future<void> _stopOutput() async {
    if (llm.isGenerating) {
      llm.abort();
      final deadline = DateTime.now().add(const Duration(seconds: 10));
      while (llm.isGenerating && DateTime.now().isBefore(deadline)) {
        await Future<void>.delayed(const Duration(milliseconds: 20));
      }
    }
    await speech.stop();
  }

  Future<void> testVoice() async {
    if (busy || state == AssistantState.listening) return;
    if (settings.voice == 'system' && !systemTtsReady) await initSystemVoice();
    _configureSpeech();
    await speech.say('Привет! Так звучит мой голос. Спросите меня о чём-нибудь.');
  }

  void newConversation() {
    _history.clear();
    entries.clear();
    notifyListeners();
  }

  /// Called by the settings page after a change.
  Future<void> settingsChanged() async {
    await settings.save();
    if (settings.voice != 'system' && ttsReady) ttsError = null;
    _configureSpeech();
    if (settings.voice == 'system' && !systemTtsReady) await initSystemVoice();
    if (state == AssistantState.idle) status = _idleStatus();
    notifyListeners();
  }

  // -------------------------------------------------------------------------
  // App lifecycle
  // -------------------------------------------------------------------------

  @override
  void didChangeAppLifecycleState(AppLifecycleState s) {
    if (s == AppLifecycleState.paused && _listening) {
      // Android does not give the microphone to apps in the background.
      _endListening(cancelled: true);
    }
  }

  static String _message(Object e) {
    if (e is LlmException) return e.message;
    if (e is PlatformException) return e.message ?? e.code;
    return e.toString().replaceFirst('Exception: ', '');
  }
}
