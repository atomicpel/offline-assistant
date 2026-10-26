import 'dart:convert';
import 'dart:io';

const String defaultSystemPrompt =
    'Ты — голосовой ассистент на телефоне, работаешь без интернета. '
    'Отвечай по-русски, кратко: одно-три предложения, подробнее — только если просят. '
    'Ответ озвучивается, поэтому без списков, разметки, эмодзи и ссылок. '
    'Свежих данных (погода, новости, курсы валют) у тебя нет — так и говори.';

/// The first version's default prompt (longer = slower); replaced on upgrade.
const String _oldDefaultSystemPrompt =
    'Ты — голосовой ассистент, который работает прямо на телефоне без интернета. '
    'Отвечай по-русски, коротко и по делу: обычно одно-три предложения, '
    'подробнее — только если об этом просят. Твой ответ будет озвучен, поэтому '
    'не используй списки, таблицы, эмодзи, ссылки и разметку. '
    'Если вопрос требует свежих данных (погода, новости, курсы валют, расписания), '
    'честно скажи, что без интернета этого не знаешь. Если не уверен — так и скажи.';

const int _settingsVersion = 2;

/// User settings, stored as JSON in the app's private folder.
class AppSettings {
  AppSettings._(this._file);

  final File _file;

  // Language model
  String? modelUri;
  String? modelName;
  int modelSize = -1;
  String? modelLocalPath; // copy in the app's private storage (loads much faster)
  int contextSize = 4096;
  int threads = 0; // 0 = automatic (fast cores)
  double temperature = 0.6;
  int maxTokens = 400;
  int historyTurns = 4;
  String systemPrompt = defaultSystemPrompt;

  // Speculative decoding: draft model (Gemma 4 assistant) copied into app storage
  String? draftPath;
  String? draftName;
  bool useDraft = true;
  bool autoCopyModel = true;
  int draftTokens = 2;

  int lastSeenBuild = 0; // for the "what's new" window

  // Speech
  String voice = 'piper'; // 'piper' (built in) or 'system'
  double speechRate = 1.0;
  double endSilence = 0.9; // seconds of silence that end a phrase
  bool preferBluetooth = true;
  bool beep = true;
  bool followUp = false; // listen again after the answer
  bool speakTypedAnswers = true;

  static Future<AppSettings> load(String dir) async {
    final s = AppSettings._(File('$dir/settings.json'));
    try {
      if (await s._file.exists()) {
        s._apply(jsonDecode(await s._file.readAsString()) as Map<String, dynamic>);
      }
    } catch (_) {
      // broken file: keep defaults
    }
    return s;
  }

  Future<void> save() async {
    final tmp = File('${_file.path}.tmp');
    await tmp.writeAsString(jsonEncode(_toJson()), flush: true);
    await tmp.rename(_file.path);
  }

  Map<String, dynamic> _toJson() => {
        'version': _settingsVersion,
        'modelUri': modelUri,
        'modelLocalPath': modelLocalPath,
        'modelName': modelName,
        'modelSize': modelSize,
        'contextSize': contextSize,
        'threads': threads,
        'temperature': temperature,
        'maxTokens': maxTokens,
        'historyTurns': historyTurns,
        'systemPrompt': systemPrompt,
        'draftPath': draftPath,
        'draftName': draftName,
        'useDraft': useDraft,
        'autoCopyModel': autoCopyModel,
        'draftTokens': draftTokens,
        'lastSeenBuild': lastSeenBuild,
        'voice': voice,
        'speechRate': speechRate,
        'endSilence': endSilence,
        'preferBluetooth': preferBluetooth,
        'beep': beep,
        'followUp': followUp,
        'speakTypedAnswers': speakTypedAnswers,
      };

  void _apply(Map<String, dynamic> j) {
    T? get<T>(String k) {
      final v = j[k];
      if (v is T) return v;
      if (T == double && v is num) return v.toDouble() as T;
      if (T == int && v is num) return v.toInt() as T;
      return null;
    }

    final version = get<int>('version') ?? 1;
    modelUri = get<String>('modelUri');
    modelLocalPath = get<String>('modelLocalPath');
    modelName = get<String>('modelName');
    modelSize = get<int>('modelSize') ?? modelSize;
    contextSize = get<int>('contextSize') ?? contextSize;
    threads = get<int>('threads') ?? threads;
    temperature = get<double>('temperature') ?? temperature;
    maxTokens = get<int>('maxTokens') ?? maxTokens;
    historyTurns = get<int>('historyTurns') ?? historyTurns;
    systemPrompt = get<String>('systemPrompt') ?? systemPrompt;
    draftPath = get<String>('draftPath');
    draftName = get<String>('draftName');
    useDraft = get<bool>('useDraft') ?? useDraft;
    autoCopyModel = get<bool>('autoCopyModel') ?? autoCopyModel;
    draftTokens = get<int>('draftTokens') ?? draftTokens;
    lastSeenBuild = get<int>('lastSeenBuild') ?? lastSeenBuild;
    voice = get<String>('voice') ?? voice;
    speechRate = get<double>('speechRate') ?? speechRate;
    endSilence = get<double>('endSilence') ?? endSilence;
    preferBluetooth = get<bool>('preferBluetooth') ?? preferBluetooth;
    beep = get<bool>('beep') ?? beep;
    followUp = get<bool>('followUp') ?? followUp;
    speakTypedAnswers = get<bool>('speakTypedAnswers') ?? speakTypedAnswers;

    if (version < 2) {
      // Version 1 had no automatic thread choice that knew about fast cores,
      // and a longer default prompt.
      threads = 0;
      if (systemPrompt == _oldDefaultSystemPrompt) systemPrompt = defaultSystemPrompt;
    }
  }
}
