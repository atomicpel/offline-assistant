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
typedef _LoadC = Pointer<Void> Function(Pointer<Utf8>, Int32, Int32, Int32);
typedef _LoadD = Pointer<Void> Function(Pointer<Utf8>, int, int, int);
typedef _ProgressC = Float Function();
typedef _ProgressD = double Function();
typedef _ErrorC = Pointer<Utf8> Function();
typedef _StrOfHandleC = Pointer<Utf8> Function(Pointer<Void>);
typedef _StartC = Int32 Function(
    Pointer<Void>, Pointer<Pointer<Utf8>>, Pointer<Pointer<Utf8>>, Int32, Float, Float, Int32, Bool);
typedef _StartD = int Function(
    Pointer<Void>, Pointer<Pointer<Utf8>>, Pointer<Pointer<Utf8>>, int, double, double, int, bool);
typedef _IntOfHandleC = Int32 Function(Pointer<Void>);
typedef _IntOfHandleD = int Function(Pointer<Void>);
typedef _VoidOfHandleC = Void Function(Pointer<Void>);
typedef _VoidOfHandleD = void Function(Pointer<Void>);

class _Bindings {
  _Bindings(DynamicLibrary lib)
      : init = lib.lookupFunction<_InitC, _InitD>('llmb_init'),
        systemInfo = lib.lookupFunction<_ErrorC, _ErrorC>('llmb_system_info'),
        load = lib.lookupFunction<_LoadC, _LoadD>('llmb_load'),
        loadProgress = lib.lookupFunction<_ProgressC, _ProgressD>('llmb_load_progress'),
        lastError = lib.lookupFunction<_ErrorC, _ErrorC>('llmb_last_error'),
        modelInfo = lib.lookupFunction<_StrOfHandleC, _StrOfHandleC>('llmb_model_info'),
        start = lib.lookupFunction<_StartC, _StartD>('llmb_start'),
        next = lib.lookupFunction<_StrOfHandleC, _StrOfHandleC>('llmb_next'),
        stopReason = lib.lookupFunction<_IntOfHandleC, _IntOfHandleD>('llmb_stop_reason'),
        abort = lib.lookupFunction<_VoidOfHandleC, _VoidOfHandleD>('llmb_abort'),
        promptTokens = lib.lookupFunction<_IntOfHandleC, _IntOfHandleD>('llmb_last_prompt_tokens'),
        reusedTokens = lib.lookupFunction<_IntOfHandleC, _IntOfHandleD>('llmb_last_reused_tokens'),
        free = lib.lookupFunction<_VoidOfHandleC, _VoidOfHandleD>('llmb_free');

  static _Bindings open() => _Bindings(DynamicLibrary.open('libllm_bridge.so'));

  final _InitD init;
  final _ErrorC systemInfo;
  final _LoadD load;
  final _ProgressD loadProgress;
  final _ErrorC lastError;
  final _StrOfHandleC modelInfo;
  final _StartD start;
  final _StrOfHandleC next;
  final _IntOfHandleD stopReason;
  final _VoidOfHandleD abort;
  final _IntOfHandleD promptTokens;
  final _IntOfHandleD reusedTokens;
  final _VoidOfHandleD free;
}

String _str(Pointer<Utf8> p) {
  if (p == nullptr) return '';
  final len = p.length;
  if (len == 0) return '';
  return utf8.decode(p.cast<Uint8>().asTypedList(len), allowMalformed: true);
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
  LlmDone(this.stop, this.error, this.code);

  final LlmStop stop;
  final String error;

  /// Result of llmb_start: 0 ok, -2 conversation too long for the context.
  final int code;
}

class LlmException implements Exception {
  LlmException(this.message);

  final String message;

  @override
  String toString() => message;
}

/// Runs llama.cpp in a background isolate.
class LlmEngine {
  LlmEngine() {
    _fromWorker.listen(_onMessage);
  }

  Isolate? _isolate;
  SendPort? _toWorker;
  final ReceivePort _fromWorker = ReceivePort();
  Completer<void>? _ready;
  Completer<String>? _loading;
  Completer<String>? _probe;
  StreamController<LlmEvent>? _active;
  int _requestId = 0;
  int _activeId = -1;

  _Bindings? _local; // for abort / progress from this isolate
  int _handle = 0;
  String _info = '';

  bool get isLoaded => _handle != 0;
  bool get isLoading => _loading != null;
  bool get isGenerating => _active != null;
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

  void _onMessage(dynamic msg) {
    if (msg is SendPort) {
      _toWorker = msg;
      _ready?.complete();
      return;
    }
    final m = msg as Map;
    switch (m['type']) {
      case 'probe':
        final p = _probe;
        _probe = null;
        p?.complete(m['info'] as String);
      case 'loaded':
        _handle = m['handle'] as int;
        _info = m['info'] as String;
        final c = _loading;
        _loading = null;
        c?.complete(_info);
      case 'loadError':
        _handle = 0;
        final c = _loading;
        _loading = null;
        c?.completeError(LlmException(m['error'] as String));
      case 'started':
        if (m['id'] == _activeId) {
          _active?.add(LlmStarted(m['prompt'] as int, m['reused'] as int, m['ms'] as int));
        }
      case 'token':
        if (m['id'] == _activeId) _active?.add(LlmToken(m['text'] as String));
      case 'done':
        if (m['id'] == _activeId) {
          final c = _active;
          _active = null;
          _activeId = -1;
          c?.add(LlmDone(_stopFrom(m['reason'] as int), m['error'] as String, m['rc'] as int));
          c?.close();
        }
      case 'fatal':
        final err = LlmException(m['error'] as String);
        final c = _loading;
        _loading = null;
        c?.completeError(err);
        final p = _probe;
        _probe = null;
        p?.completeError(err);
        final a = _active;
        _active = null;
        a?.add(LlmDone(LlmStop.error, err.message, -1));
        a?.close();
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
    await _ensureStarted();
    final existing = _probe;
    if (existing != null) return existing.future;
    final c = Completer<String>();
    _probe = c;
    _toWorker!.send({'cmd': 'probe', 'backendDir': backendDir});
    return c.future;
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
    if (_loading != null) throw LlmException('Модель уже загружается');
    await _ensureStarted();
    final c = Completer<String>();
    _loading = c;
    _handle = 0;
    _info = '';
    _toWorker!.send({
      'cmd': 'load',
      'fd': fd,
      'path': path,
      'ctx': contextSize,
      'threads': threads,
      'backendDir': backendDir,
    });
    return c.future;
  }

  Future<void> unload() async {
    if (_toWorker == null || isGenerating) return;
    _toWorker!.send({'cmd': 'unload'});
    _handle = 0;
    _info = '';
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
    if (_handle == 0 || !isGenerating) return;
    try {
      _local ??= _Bindings.open();
      _local!.abort(Pointer<Void>.fromAddress(_handle));
    } catch (_) {}
  }

  void dispose() {
    _toWorker?.send({'cmd': 'exit'});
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

  rx.listen((dynamic msg) {
    final m = msg as Map;
    try {
      b ??= _Bindings.open();
    } catch (e) {
      toMain.send({'type': 'fatal', 'error': 'Не удалось загрузить libllm_bridge.so: $e'});
      return;
    }
    final lib = b!;

    int ensureInit(String backendDir) {
      final dir = backendDir.toNativeUtf8();
      final devices = lib.init(dir);
      malloc.free(dir);
      return devices; // llmb_init does the real work only once
    }

    switch (m['cmd']) {
      case 'probe':
        ensureInit(m['backendDir'] as String);
        toMain.send({'type': 'probe', 'info': _str(lib.systemInfo())});

      case 'load':
        freeModel();
        ensureInit(m['backendDir'] as String); // llmb_load reports a missing backend itself
        final path = (m['path'] as String).toNativeUtf8();
        handle = lib.load(path, m['fd'] as int, m['ctx'] as int, m['threads'] as int);
        malloc.free(path);
        if (handle == nullptr) {
          toMain.send({'type': 'loadError', 'error': _str(lib.lastError())});
        } else {
          toMain.send({'type': 'loaded', 'handle': handle.address, 'info': _str(lib.modelInfo(handle))});
        }

      case 'unload':
        freeModel();

      case 'generate':
        final id = m['id'] as int;
        if (handle == nullptr) {
          toMain.send({'type': 'done', 'id': id, 'rc': -1, 'reason': 5, 'error': 'Модель не загружена'});
          return;
        }
        final roles = (m['roles'] as List).cast<String>();
        final contents = (m['contents'] as List).cast<String>();
        final n = roles.length;
        final rp = calloc<Pointer<Utf8>>(n);
        final cp = calloc<Pointer<Utf8>>(n);
        for (var i = 0; i < n; i++) {
          rp[i] = roles[i].toNativeUtf8();
          cp[i] = contents[i].toNativeUtf8();
        }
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
        for (var i = 0; i < n; i++) {
          malloc.free(rp[i]);
          malloc.free(cp[i]);
        }
        calloc.free(rp);
        calloc.free(cp);

        if (rc != 0) {
          toMain.send({
            'type': 'done',
            'id': id,
            'rc': rc,
            'reason': lib.stopReason(handle),
            'error': _str(lib.lastError()),
          });
          return;
        }
        toMain.send({
          'type': 'started',
          'id': id,
          'prompt': lib.promptTokens(handle),
          'reused': lib.reusedTokens(handle),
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
        });

      case 'exit':
        freeModel();
        rx.close();
    }
  });
}
