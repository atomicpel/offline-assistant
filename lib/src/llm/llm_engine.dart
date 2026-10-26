import 'dart:async';
import 'dart:convert';
import 'dart:ffi';
import 'dart:isolate';

import 'package:ffi/ffi.dart';

// ---------------------------------------------------------------------------
// FFI bindings for android/app/src/main/cpp/llm_bridge.h
// ---------------------------------------------------------------------------

typedef _InitC = Int32 Function(Pointer<Utf8>);
typedef _InitD = int Function(Pointer<Utf8>);
typedef _LoadC = Pointer<Void> Function(Pointer<Utf8>, Int32, Int32, Int32, Int32);
typedef _LoadD = Pointer<Void> Function(Pointer<Utf8>, int, int, int, int);
typedef _ProgressC = Float Function();
typedef _ProgressD = double Function();
typedef _StrC = Pointer<Utf8> Function();
typedef _StrOfHandleC = Pointer<Utf8> Function(Pointer<Void>);
typedef _MsgsC = Int32 Function(Pointer<Void>, Pointer<Pointer<Utf8>>, Pointer<Pointer<Utf8>>, Int32, Bool);
typedef _MsgsD = int Function(Pointer<Void>, Pointer<Pointer<Utf8>>, Pointer<Pointer<Utf8>>, int, bool);
typedef _StartC = Int32 Function(
    Pointer<Void>, Pointer<Pointer<Utf8>>, Pointer<Pointer<Utf8>>, Int32, Float, Float, Int32, Bool);
typedef _StartD = int Function(
    Pointer<Void>, Pointer<Pointer<Utf8>>, Pointer<Pointer<Utf8>>, int, double, double, int, bool);
typedef _IntOfHandleC = Int32 Function(Pointer<Void>);
typedef _IntOfHandleD = int Function(Pointer<Void>);
typedef _VoidOfHandleC = Void Function(Pointer<Void>);
typedef _VoidOfHandleD = void Function(Pointer<Void>);
typedef _ThreadsC = Void Function(Pointer<Void>, Int32, Int32);
typedef _ThreadsD = void Function(Pointer<Void>, int, int);
typedef _BenchC = Pointer<Utf8> Function(Pointer<Void>, Int32, Int32);
typedef _BenchD = Pointer<Utf8> Function(Pointer<Void>, int, int);
typedef _DraftC = Int32 Function(Pointer<Void>, Pointer<Utf8>, Int32);
typedef _DraftD = int Function(Pointer<Void>, Pointer<Utf8>, int);

class _Bindings {
  _Bindings(DynamicLibrary lib)
      : init = lib.lookupFunction<_InitC, _InitD>('llmb_init'),
        systemInfo = lib.lookupFunction<_StrC, _StrC>('llmb_system_info'),
        load = lib.lookupFunction<_LoadC, _LoadD>('llmb_load'),
        loadProgress = lib.lookupFunction<_ProgressC, _ProgressD>('llmb_load_progress'),
        lastError = lib.lookupFunction<_StrC, _StrC>('llmb_last_error'),
        modelInfo = lib.lookupFunction<_StrOfHandleC, _StrOfHandleC>('llmb_model_info'),
        setThreads = lib.lookupFunction<_ThreadsC, _ThreadsD>('llmb_set_threads'),
        prefill = lib.lookupFunction<_MsgsC, _MsgsD>('llmb_prefill'),
        start = lib.lookupFunction<_StartC, _StartD>('llmb_start'),
        next = lib.lookupFunction<_StrOfHandleC, _StrOfHandleC>('llmb_next'),
        stopReason = lib.lookupFunction<_IntOfHandleC, _IntOfHandleD>('llmb_stop_reason'),
        stats = lib.lookupFunction<_StrOfHandleC, _StrOfHandleC>('llmb_stats'),
        bench = lib.lookupFunction<_BenchC, _BenchD>('llmb_bench'),
        abort = lib.lookupFunction<_VoidOfHandleC, _VoidOfHandleD>('llmb_abort'),
        loadDraft = lib.lookupFunction<_DraftC, _DraftD>('llmb_load_draft'),
        unloadDraft = lib.lookupFunction<_VoidOfHandleC, _VoidOfHandleD>('llmb_unload_draft'),
        free = lib.lookupFunction<_VoidOfHandleC, _VoidOfHandleD>('llmb_free');

  static _Bindings open() => _Bindings(DynamicLibrary.open('libllm_bridge.so'));

  final _InitD init;
  final _StrC systemInfo;
  final _LoadD load;
  final _ProgressD loadProgress;
  final _StrC lastError;
  final _StrOfHandleC modelInfo;
  final _ThreadsD setThreads;
  final _MsgsD prefill;
  final _StartD start;
  final _StrOfHandleC next;
  final _IntOfHandleD stopReason;
  final _StrOfHandleC stats;
  final _BenchD bench;
  final _VoidOfHandleD abort;
  final _DraftD loadDraft;
  final _VoidOfHandleD unloadDraft;
  final _VoidOfHandleD free;
}

String _str(Pointer<Utf8> p) {
  if (p == nullptr) return '';
  final len = p.length;
  if (len == 0) return '';
  return utf8.decode(p.cast<Uint8>().asTypedList(len), allowMalformed: true);
}

Map<String, dynamic> _json(String s) {
  if (s.isEmpty) return const {};
  try {
    return Map<String, dynamic>.from(jsonDecode(s) as Map);
  } catch (_) {
    return const {};
  }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

class ChatMessage {
  const ChatMessage(this.role, this.content);

  final String role; // system | user | assistant
  final String content;
}

enum LlmStop { endOfTurn, maxTokens, contextFull, aborted, error }

sealed class LlmEvent {}

class LlmStarted extends LlmEvent {
  LlmStarted(this.promptTokens, this.reusedTokens, this.promptMs);

  final int promptTokens;
  final int reusedTokens;
  final int promptMs;
}

class LlmToken extends LlmEvent {
  LlmToken(this.text);

  final String text;
}

class LlmDone extends LlmEvent {
  LlmDone(this.stop, this.error, this.code, [this.stats = const {}]);

  final LlmStop stop;
  final String error;

  /// Result of llmb_start: 0 ok, -2 conversation too long for the context.
  final int code;

  /// See llmb_stats() in llm_bridge.h.
  final Map<String, dynamic> stats;
}

/// Result of a speed measurement.
class LlmBench {
  LlmBench(this.threads, this.prompt, this.gen, this.majflt);

  final int threads;

  /// Tokens per second when reading a prompt / when generating.
  final double prompt;
  final double gen;
  final int majflt;

  /// Time for a typical voice exchange: a 40-token question, a 60-token answer.
  double get exchangeSeconds =>
      (prompt > 0 ? 40 / prompt : 99) + (gen > 0 ? 60 / gen : 99);
}

class LlmException implements Exception {
  LlmException(this.message);

  final String message;

  @override
  String toString() => message;
}

/// Runs llama.cpp in a background isolate. Commands are executed one after
/// another; the reply to each command arrives through [_pending].
class LlmEngine {
  LlmEngine() {
    _fromWorker.listen(_onMessage);
  }

  Isolate? _isolate;
  SendPort? _toWorker;
  final ReceivePort _fromWorker = ReceivePort();
  Completer<void>? _ready;
  final Map<int, Completer<Map>> _pending = {};
  int _requestId = 0;

  StreamController<LlmEvent>? _active;
  int _activeId = -1;
  bool _loading = false;
  int _busy = 0; // commands in flight that use the model (prefill, bench)

  _Bindings? _local; // for abort / progress from this isolate
  int _handle = 0;
  String _info = '';

  bool get isLoaded => _handle != 0;
  bool draftLoaded = false;
  bool get isLoading => _loading;
  bool get isGenerating => _active != null;
  bool get isBusy => _busy > 0;
  String get info => _info;

  double get loadProgress {
    if (!isLoading) return isLoaded ? 1 : 0;
    try {
      _local ??= _Bindings.open();
      return _local!.loadProgress();
    } catch (_) {
      return 0;
    }
  }

  Future<void> _ensureStarted() async {
    if (_toWorker != null) return;
    if (_ready != null) return _ready!.future;
    final ready = Completer<void>();
    _ready = ready;
    try {
      _isolate = await Isolate.spawn(_llmWorker, _fromWorker.sendPort, debugName: 'llm');
    } catch (e) {
      _ready = null;
      throw LlmException('Не удалось запустить поток модели: $e');
    }
    return ready.future;
  }

  Future<Map> _request(Map<String, Object?> msg) async {
    await _ensureStarted();
    final id = ++_requestId;
    final c = Completer<Map>();
    _pending[id] = c;
    _toWorker!.send({...msg, 'id': id});
    return c.future;
  }

  void _onMessage(dynamic msg) {
    if (msg is SendPort) {
      _toWorker = msg;
      _ready?.complete();
      return;
    }
    final m = msg as Map;
    final id = m['id'] as int?;
    switch (m['type']) {
      case 'started':
        if (id == _activeId) {
          _active?.add(LlmStarted(m['prompt'] as int, m['reused'] as int, m['ms'] as int));
        }
      case 'token':
        if (id == _activeId) _active?.add(LlmToken(m['text'] as String));
      case 'done':
        if (id == _activeId) {
          final c = _active;
          _active = null;
          _activeId = -1;
          c?.add(LlmDone(_stopFrom(m['reason'] as int), m['error'] as String, m['rc'] as int,
              _json(m['stats'] as String? ?? '')));
          c?.close();
        }
      case 'fatal':
        final err = LlmException(m['error'] as String);
        for (final c in _pending.values) {
          c.completeError(err);
        }
        _pending.clear();
        final a = _active;
        _active = null;
        a?.add(LlmDone(LlmStop.error, err.message, -1));
        a?.close();
      default:
        _pending.remove(id)?.complete(m);
    }
  }

  static LlmStop _stopFrom(int r) => switch (r) {
        1 => LlmStop.endOfTurn,
        2 => LlmStop.maxTokens,
        3 => LlmStop.contextFull,
        4 => LlmStop.aborted,
        _ => LlmStop.error,
      };

  /// Loads the llama.cpp CPU backends and describes them (devices, CPU features).
  Future<String> probe(String backendDir) async {
    final r = await _request({'cmd': 'probe', 'backendDir': backendDir});
    return r['info'] as String;
  }

  /// Loads a model from an open file descriptor (or a path). Returns the model description.
  Future<String> load({
    int fd = -1,
    String path = '',
    required int contextSize,
    required int threads,
    required String backendDir,
  }) async {
    if (isGenerating) throw LlmException('Нельзя менять модель во время ответа');
    if (_loading) throw LlmException('Модель уже загружается');
    _loading = true;
    _handle = 0;
    _info = '';
    try {
      final r = await _request({
        'cmd': 'load',
        'fd': fd,
        'path': path,
        'ctx': contextSize,
        'threads': threads,
        'backendDir': backendDir,
      });
      if (r['type'] == 'loadError') throw LlmException(r['error'] as String);
      _handle = r['handle'] as int;
      _info = r['info'] as String;
      return _info;
    } finally {
      _loading = false;
    }
  }

  Future<void> unload() async {
    if (_toWorker == null || isGenerating) return;
    _abortNative(); // stop a running prefill
    _handle = 0;
    draftLoaded = false;
    _info = '';
    await _request({'cmd': 'unload'});
  }

  /// Speculative decoding with a draft model (Gemma 4 assistant).
  Future<void> loadDraft(String path, int nDraft) async {
    if (!isLoaded) throw LlmException('Модель не загружена');
    if (isGenerating) throw LlmException('Модель занята ответом');
    draftLoaded = false;
    final r = await _request({'cmd': 'draft', 'path': path, 'n': nDraft});
    if ((r['rc'] as int) != 0) throw LlmException(r['error'] as String);
    draftLoaded = true;
  }

  Future<void> unloadDraft() async {
    if (!isLoaded || !draftLoaded) return;
    draftLoaded = false;
    await _request({'cmd': 'undraft'});
  }

  /// Stops a running speed measurement or prefill.
  void cancelWork() => _abortNative();

  void setThreads(int threads) {
    if (!isLoaded) return;
    _toWorker?.send({'cmd': 'threads', 'threads': threads, 'id': ++_requestId});
  }

  /// Evaluates the system prompt and history ahead of the next question.
  /// Returns the number of newly processed tokens (negative on error/abort).
  Future<int> prefill(List<ChatMessage> messages) async {
    if (!isLoaded) return 0;
    _busy++;
    try {
      final r = await _request({
        'cmd': 'prefill',
        'roles': [for (final m in messages) m.role],
        'contents': [for (final m in messages) m.content],
      });
      return r['n'] as int;
    } finally {
      _busy--;
    }
  }

  /// Measures speed with the given number of threads (clears the cache).
  Future<LlmBench> bench(int threads, {int prompt = 64, int gen = 24}) async {
    if (!isLoaded) throw LlmException('Модель не загружена');
    if (isGenerating) throw LlmException('Модель занята ответом');
    _busy++;
    try {
      final r = await _request({'cmd': 'bench', 'threads': threads, 'prompt': prompt, 'gen': gen});
      final j = _json(r['result'] as String);
      if (j.isEmpty) throw LlmException('Замер не удался');
      return LlmBench(threads, (j['pp'] as num).toDouble(), (j['tg'] as num).toDouble(),
          (j['majflt'] as num?)?.toInt() ?? 0);
    } finally {
      _busy--;
    }
  }

  /// Streams the reply to [messages]. Only one generation at a time.
  Stream<LlmEvent> generate(
    List<ChatMessage> messages, {
    double temperature = 0.6,
    double topP = 0.95,
    int maxTokens = 400,
    bool thinking = false,
  }) {
    if (!isLoaded) throw LlmException('Модель не загружена');
    if (isGenerating) throw LlmException('Предыдущий ответ ещё не закончен');
    final id = ++_requestId;
    _activeId = id;
    final controller = StreamController<LlmEvent>();
    _active = controller;
    _toWorker!.send({
      'cmd': 'generate',
      'id': id,
      'roles': [for (final m in messages) m.role],
      'contents': [for (final m in messages) m.content],
      'temperature': temperature,
      'topP': topP,
      'maxTokens': maxTokens,
      'thinking': thinking,
    });
    return controller.stream;
  }

  /// Stops the current generation (prompt processing included) as soon as possible.
  void abort() {
    if (!isGenerating) return;
    _abortNative();
  }

  void _abortNative() {
    if (_handle == 0) return;
    try {
      _local ??= _Bindings.open();
      _local!.abort(Pointer<Void>.fromAddress(_handle));
    } catch (_) {}
  }

  void dispose() {
    _toWorker?.send({'cmd': 'exit', 'id': 0});
    _isolate?.kill(priority: Isolate.beforeNextEvent);
    _isolate = null;
    _fromWorker.close();
  }
}

// ---------------------------------------------------------------------------
// Worker isolate
// ---------------------------------------------------------------------------

void _llmWorker(SendPort toMain) {
  final rx = ReceivePort();
  toMain.send(rx.sendPort);

  _Bindings? b;
  Pointer<Void> handle = nullptr;

  void freeModel() {
    if (handle != nullptr) {
      b!.free(handle);
      handle = nullptr;
    }
  }

  (Pointer<Pointer<Utf8>>, Pointer<Pointer<Utf8>>, int) toNative(Map m) {
    final roles = (m['roles'] as List).cast<String>();
    final contents = (m['contents'] as List).cast<String>();
    final n = roles.length;
    final rp = calloc<Pointer<Utf8>>(n);
    final cp = calloc<Pointer<Utf8>>(n);
    for (var i = 0; i < n; i++) {
      rp[i] = roles[i].toNativeUtf8();
      cp[i] = contents[i].toNativeUtf8();
    }
    return (rp, cp, n);
  }

  void freeNative(Pointer<Pointer<Utf8>> rp, Pointer<Pointer<Utf8>> cp, int n) {
    for (var i = 0; i < n; i++) {
      malloc.free(rp[i]);
      malloc.free(cp[i]);
    }
    calloc.free(rp);
    calloc.free(cp);
  }

  rx.listen((dynamic msg) {
    final m = msg as Map;
    final id = m['id'] as int;
    try {
      b ??= _Bindings.open();
    } catch (e) {
      toMain.send({'type': 'fatal', 'id': id, 'error': 'Не удалось загрузить libllm_bridge.so: $e'});
      return;
    }
    final lib = b!;

    void ensureInit(String backendDir) {
      final dir = backendDir.toNativeUtf8();
      lib.init(dir); // does the real work only once
      malloc.free(dir);
    }

    switch (m['cmd']) {
      case 'probe':
        ensureInit(m['backendDir'] as String);
        toMain.send({'type': 'probe', 'id': id, 'info': _str(lib.systemInfo())});

      case 'load':
        freeModel();
        ensureInit(m['backendDir'] as String); // llmb_load reports a missing backend itself
        final path = (m['path'] as String).toNativeUtf8();
        final threads = m['threads'] as int;
        handle = lib.load(path, m['fd'] as int, m['ctx'] as int, threads, threads);
        malloc.free(path);
        if (handle == nullptr) {
          toMain.send({'type': 'loadError', 'id': id, 'error': _str(lib.lastError())});
        } else {
          toMain.send({'type': 'loaded', 'id': id, 'handle': handle.address, 'info': _str(lib.modelInfo(handle))});
        }

      case 'unload':
        freeModel();
        toMain.send({'type': 'unloaded', 'id': id});

      case 'draft':
        if (handle == nullptr) {
          toMain.send({'type': 'draft', 'id': id, 'rc': -1, 'error': 'Модель не загружена'});
          return;
        }
        final p = (m['path'] as String).toNativeUtf8();
        final rc = lib.loadDraft(handle, p, m['n'] as int);
        malloc.free(p);
        toMain.send({'type': 'draft', 'id': id, 'rc': rc, 'error': rc == 0 ? '' : _str(lib.lastError())});

      case 'undraft':
        if (handle != nullptr) lib.unloadDraft(handle);
        toMain.send({'type': 'undraft', 'id': id});

      case 'threads':
        if (handle != nullptr) {
          final t = m['threads'] as int;
          lib.setThreads(handle, t, t);
        }

      case 'prefill':
        if (handle == nullptr) {
          toMain.send({'type': 'prefilled', 'id': id, 'n': 0});
          return;
        }
        final (rp, cp, n) = toNative(m);
        final r = lib.prefill(handle, rp, cp, n, false);
        freeNative(rp, cp, n);
        toMain.send({'type': 'prefilled', 'id': id, 'n': r});

      case 'bench':
        var result = '';
        if (handle != nullptr) {
          final t = m['threads'] as int;
          lib.setThreads(handle, t, t);
          lib.bench(handle, 8, 2); // warm-up
          result = _str(lib.bench(handle, m['prompt'] as int, m['gen'] as int));
        }
        toMain.send({'type': 'bench', 'id': id, 'result': result});

      case 'generate':
        if (handle == nullptr) {
          toMain.send({'type': 'done', 'id': id, 'rc': -1, 'reason': 5, 'error': 'Модель не загружена'});
          return;
        }
        final (rp, cp, n) = toNative(m);
        final sw = Stopwatch()..start();
        final rc = lib.start(
          handle,
          rp,
          cp,
          n,
          (m['temperature'] as num).toDouble(),
          (m['topP'] as num).toDouble(),
          m['maxTokens'] as int,
          m['thinking'] as bool,
        );
        freeNative(rp, cp, n);

        if (rc != 0) {
          toMain.send({
            'type': 'done',
            'id': id,
            'rc': rc,
            'reason': lib.stopReason(handle),
            'error': _str(lib.lastError()),
            'stats': _str(lib.stats(handle)),
          });
          return;
        }
        final s = _json(_str(lib.stats(handle)));
        toMain.send({
          'type': 'started',
          'id': id,
          'prompt': (s['prompt'] as num?)?.toInt() ?? 0,
          'reused': (s['reused'] as num?)?.toInt() ?? 0,
          'ms': sw.elapsedMilliseconds,
        });
        // Synchronous loop: abort comes from the main isolate through llmb_abort().
        while (true) {
          final p = lib.next(handle);
          if (p == nullptr) break;
          final text = _str(p);
          if (text.isNotEmpty) toMain.send({'type': 'token', 'id': id, 'text': text});
        }
        final reason = lib.stopReason(handle);
        toMain.send({
          'type': 'done',
          'id': id,
          'rc': 0,
          'reason': reason,
          'error': reason == 5 ? _str(lib.lastError()) : '',
          'stats': _str(lib.stats(handle)),
        });

      case 'exit':
        freeModel();
        rx.close();
    }
  });
}
