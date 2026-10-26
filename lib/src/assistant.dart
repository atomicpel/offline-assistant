import 'dart:async';
import 'dart:io';
import 'dart:math';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import 'app_log.dart';
import 'changelog.dart';
import 'llm/cpu_info.dart';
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

  final CpuInfo cpu = CpuInfo.detect();
  List<LlmBench> speedResults = const [];
  bool speedTesting = false;
  bool _speedCancel = false;
  String? draftError;
  bool draftLoading = false;
  double? copyProgress; // copying the model into the app's storage
  String? memoryWarning;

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
    if (settingsLoaded && settings.threads > 0) return min(settings.threads, cpu.total);
    return cpu.defaultThreads;
  }

  bool get modelCopied {
    final p = settings.modelLocalPath;
    return p != null && File(p).existsSync();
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
    logMsg('Процессор: ${cpu.description}; потоков для нейросети: $threadCount');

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

  void _checkMemory() {
    final total = (device['totalRamMb'] as int?) ?? 0;
    final size = settings.modelSize > 0 ? settings.modelSize ~/ (1024 * 1024) : 0;
    memoryWarning = (total > 0 && size > total * 0.55)
        ? 'Модель (${(size / 1024).toStringAsFixed(1)} ГБ) велика для памяти телефона '
            '(${(total / 1024).toStringAsFixed(1)} ГБ): ответы будут медленными, лучше модель поменьше.'
        : null;
    if (memoryWarning != null) logMsg(memoryWarning!);
  }

  Future<void> _afterLoad() async {
    await _loadDraft();
    await warmUp();
  }

  bool get draftAvailable {
    final p = settings.draftPath;
    return p != null && File(p).existsSync();
  }

  /// Loads the speculative decoding helper model if it is chosen and enabled.
  Future<void> _loadDraft() async {
    draftError = null;
    if (!llm.isLoaded) return;
    if (!settings.useDraft || !draftAvailable) {
      await llm.unloadDraft();
      notifyListeners();
      return;
    }
    draftLoading = true;
    notifyListeners();
    final sw = Stopwatch()..start();
    try {
      await llm.loadDraft(settings.draftPath!, settings.draftTokens);
      logMsg('Ускоритель включён: ${settings.draftName}, угадывает по ${settings.draftTokens} '
          'ток., загружен за ${(sw.elapsedMilliseconds / 1000).toStringAsFixed(1)} с');
    } catch (e) {
      draftError = _message(e);
      logMsg('Ускоритель: $draftError');
    } finally {
      draftLoading = false;
      notifyListeners();
    }
  }

  Future<void> pickDraft() async {
    final r = await native.pickModel();
    if (r == null) return;
    final name = (r['name'] as String?) ?? '';
    if (!name.toLowerCase().endsWith('.gguf')) {
      draftError = 'Нужен файл .gguf';
      notifyListeners();
      return;
    }
    draftLoading = true;
    draftError = null;
    notifyListeners();
    try {
      final path = await native.copyModel(r['uri'] as String, name, folder: 'draft');
      settings
        ..draftPath = path
        ..draftName = name
        ..useDraft = true;
      await settings.save();
    } catch (e) {
      draftError = _message(e);
      draftLoading = false;
      notifyListeners();
      return;
    }
    await _reloadDraft();
  }

  Future<void> setUseDraft(bool value) async {
    settings.useDraft = value;
    await settings.save();
    await _reloadDraft();
  }

  Future<void> setDraftTokens(int n) async {
    settings.draftTokens = n;
    await settings.save();
    await _reloadDraft();
  }

  Future<void> removeDraft() async {
    final p = settings.draftPath;
    settings
      ..draftPath = null
      ..draftName = null;
    await settings.save();
    await _reloadDraft();
    if (p != null) await native.deleteFile(p);
  }

  Future<void> _reloadDraft() async {
    if (busy || state == AssistantState.listening) await stopAll();
    final running = _warming;
    if (running != null) await running;
    await _loadDraft();
    await warmUp();
  }

  // ---- what's new -------------------------------------------------------------

  int get buildNumber => (device['versionCode'] as num?)?.toInt() ?? 0;
  String get versionName => (device['versionName'] as String?) ?? '';

  /// Changelog entries the user has not seen yet (empty right after a fresh install).
  List<ChangelogEntry> unseenChangelog() {
    if (!settingsLoaded || buildNumber == 0) return const [];
    final seen = settings.lastSeenBuild;
    if (seen >= buildNumber) return const [];
    final entries = changelog.where((e) => e.build > seen && e.build <= buildNumber).toList();
    if (entries.isEmpty && seen == 0) return const [];
    return entries.isEmpty ? changelog.take(1).toList() : entries;
  }

  Future<void> markChangelogSeen() async {
    if (!settingsLoaded || buildNumber == 0) return;
    settings.lastSeenBuild = buildNumber;
    await settings.save();
  }

  /// System prompt + history, without the next question.
  List<ChatMessage> _contextMessages() => [
        ChatMessage('system', '${settings.systemPrompt}\nСегодня ${dateForPrompt(DateTime.now())}.'),
        ..._history,
      ];

  Future<void>? _warming;

  /// Processes the system prompt and the conversation so far in advance, so
  /// that only the new question has to be read when it arrives.
  Future<void> warmUp() async {
    if (!llm.isLoaded || llm.isGenerating || speedTesting) return;
    final running = _warming;
    if (running != null) return running;
    final f = () async {
      final sw = Stopwatch()..start();
      try {
        final n = await llm.prefill(_contextMessages());
        if (n > 0) logMsg('Подготовлено заранее: $n токенов за ${(sw.elapsedMilliseconds / 1000).toStringAsFixed(1)} с');
      } catch (e) {
        logMsg('Подготовка контекста: ${_message(e)}');
      }
    }();
    _warming = f;
    try {
      await f;
    } finally {
      _warming = null;
    }
  }

  /// Forgets a conversation that has been idle for a while.
  void _expireHistory() {
    final now = DateTime.now();
    if (now.difference(_lastInteraction) > const Duration(minutes: 15) && _history.isNotEmpty) {
      _history.clear();
      entries.add(ChatEntry('info', 'Новый разговор'));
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
    final oldCopy = settings.modelLocalPath;
    settings
      ..modelUri = r['uri'] as String
      ..modelName = name
      ..modelSize = (r['size'] as int?) ?? -1
      ..modelLocalPath = null;
    await settings.save();
    if (oldCopy != null) await native.deleteFile(oldCopy);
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
      // Reading the model through shared storage (Download) is slow, and after
      // the system drops the cached pages every answer re-reads gigabytes
      // through it. Copy it into the app's own storage once.
      if (!modelCopied && settings.autoCopyModel) await _copyModelFile();
      final local = modelCopied ? settings.modelLocalPath! : null;
      final fd = local == null ? await native.openModelFd(uri) : -1;
      final info = await llm.load(
        fd: fd,
        path: local ?? '',
        contextSize: settings.contextSize,
        threads: threadCount,
        backendDir: device['nativeLibDir'] as String,
      );
      logMsg('Модель загружена за ${(sw.elapsedMilliseconds / 1000).toStringAsFixed(1)} с '
          '(${local == null ? 'из выбранного файла' : 'из памяти приложения'}, потоков $threadCount): $info');
      _checkMemory();
      unawaited(_afterLoad());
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
      case 'copy':
        // The helper model is copied with its own indicator (draftLoading).
        if (e['folder'] == 'draft' || copyProgress == null) return;
        final total = (e['total'] as int?) ?? 0;
        copyProgress = total > 0 ? ((e['done'] as int?) ?? 0) / total : null;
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
    _expireHistory();
    unawaited(warmUp()); // runs while the user is speaking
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

    _expireHistory();
    _lastInteraction = DateTime.now();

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

    if (speedTesting) {
      entries.add(ChatEntry('info', 'Идёт тест скорости, подождите несколько секунд'));
      notifyListeners();
      _afterAnswer(false, turn);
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
    final st = result?.stats ?? const <String, dynamic>{};
    final nGen = (st['gen'] as num?)?.toInt() ?? 0;
    final genMs = (st['gen_ms'] as num?)?.toDouble() ?? 0;
    final promptTokens = (st['prompt'] as num?)?.toInt() ?? started?.promptTokens ?? 0;
    final reused = (st['reused'] as num?)?.toInt() ?? started?.reusedTokens ?? 0;
    final promptMs = (st['prompt_ms'] as num?)?.toDouble() ?? 0;
    final newTokens = promptTokens - reused;
    entry.meta = [
      if (firstTokenMs != null) 'первые слова через ${(firstTokenMs / 1000).toStringAsFixed(1)} с',
      if (nGen > 1 && genMs > 0) '${(nGen * 1000 / genMs).toStringAsFixed(1)} ток/с',
      if (((st['drafted'] as num?) ?? 0) > 0)
        'угадано ${(100 * (st['accepted'] as num) / (st['drafted'] as num)).round()}%',
      'всего ${(total / 1000).toStringAsFixed(1)} с',
    ].join(' · ');
    logMsg('Ответ: ${entry.meta}; запрос $promptTokens ток., из кэша $reused, '
        'новых $newTokens за ${(promptMs / 1000).toStringAsFixed(1)} с'
        '${newTokens > 0 && promptMs > 0 ? ' (${(newTokens * 1000 / promptMs).toStringAsFixed(0)} ток/с)' : ''}; '
        'сгенерировано $nGen ток. за ${(genMs / 1000).toStringAsFixed(1)} с'
        '${(st['hidden'] as num? ?? 0) > 0 ? ', служебных ${st['hidden']}' : ''}; '
        'потоков ${st['threads'] ?? threadCount}; чтений с диска ${st['majflt'] ?? '?'}; '
        '${(st['spec'] ?? 0) == 1 ? 'ускоритель: угадано ${st['accepted']} из ${st['drafted']}; ' : ''}'
        'окончание: ${result?.stop.name ?? '?'}');
    notifyListeners();
    unawaited(warmUp()); // prepare the history for the next question while speaking

    if (speak && turn == _turn) {
      state = AssistantState.speaking;
      notifyListeners();
      await speech.finish();
    }
    _afterAnswer(spoken, turn);
  }

  List<ChatMessage> _buildMessages(String question) => [
        ..._contextMessages(),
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

  /// Measures speed with several thread counts and keeps the fastest.
  Future<void> runSpeedTest() async {
    if (!llm.isLoaded || speedTesting || busy || state == AssistantState.listening) return;
    final running = _warming;
    if (running != null) await running;
    speedTesting = true;
    _speedCancel = false;
    speedResults = const [];
    notifyListeners();
    final results = <LlmBench>[];
    try {
      for (final t in cpu.candidates) {
        if (_speedCancel) break;
        final r = await llm.bench(t);
        if (_speedCancel) break;
        results.add(r);
        speedResults = List.unmodifiable(results);
        logMsg('Тест скорости: потоков $t — чтение ${r.prompt.toStringAsFixed(1)} ток/с, '
            'ответ ${r.gen.toStringAsFixed(1)} ток/с, чтений с диска ${r.majflt}');
        notifyListeners();
      }
      if (_speedCancel || results.isEmpty) {
        logMsg('Тест скорости остановлен');
        llm.setThreads(threadCount);
        return;
      }
      results.sort((a, b) => a.exchangeSeconds.compareTo(b.exchangeSeconds));
      final best = results.first.threads;
      settings.threads = best;
      await settings.save();
      llm.setThreads(best);
      logMsg('Тест скорости: выбрано потоков $best');
    } catch (e) {
      logMsg(_speedCancel ? 'Тест скорости остановлен' : 'Тест скорости: ${_message(e)}');
      llm.setThreads(threadCount);
    } finally {
      speedTesting = false;
      notifyListeners();
    }
    unawaited(warmUp()); // the test cleared the cache
  }

  void cancelSpeedTest() {
    if (!speedTesting) return;
    _speedCancel = true;
    llm.cancelWork();
    notifyListeners();
  }

  /// Copies the selected model into the app's private storage (loads much faster).
  Future<void> copyModelToApp() async {
    if (settings.modelUri == null || copyProgress != null) return;
    settings.autoCopyModel = true;
    await settings.save();
    await loadModel();
  }

  /// Copies the selected model file into the app's storage. Returns false
  /// (and keeps using the original file) if it could not be copied.
  Future<bool> _copyModelFile() async {
    final uri = settings.modelUri;
    if (uri == null) return false;
    copyProgress = 0;
    if (state == AssistantState.idle) status = 'Копирую модель в память приложения (один раз)…';
    notifyListeners();
    try {
      final sw = Stopwatch()..start();
      final path = await native.copyModel(uri, settings.modelName ?? 'model.gguf');
      settings.modelLocalPath = path;
      await settings.save();
      logMsg('Модель скопирована в память приложения за ${(sw.elapsedMilliseconds / 1000).toStringAsFixed(0)} с');
      return true;
    } catch (e) {
      final msg = _message(e);
      logMsg('Копирование модели: $msg — работаю с исходным файлом');
      if (msg.contains('отменено')) {
        settings.autoCopyModel = false;
        await settings.save();
      }
      return false;
    } finally {
      copyProgress = null;
      if (state == AssistantState.idle) status = 'Загружаю модель…';
      notifyListeners();
    }
  }

  Future<void> cancelCopy() => native.cancelCopy();

  Future<void> deleteModelCopy() async {
    final p = settings.modelLocalPath;
    if (p == null) return;
    settings
      ..modelLocalPath = null
      ..autoCopyModel = false;
    await settings.save();
    await native.deleteFile(p);
    logMsg('Копия модели удалена');
    notifyListeners();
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
