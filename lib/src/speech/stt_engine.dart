import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:sherpa_onnx/sherpa_onnx.dart' as so;

/// Events from the recognizer.
sealed class SttEvent {}

/// Voice activity detector started hearing speech (sent on each start).
class SttSpeechStarted extends SttEvent {}

/// A finished phrase (VAD saw speech followed by silence). Text may be empty.
class SttPhrase extends SttEvent {
  SttPhrase(this.text);

  final String text;
}

/// Flush finished: everything buffered was recognized.
class SttFlushed extends SttEvent {}

/// Speech recognition: Silero VAD + GigaAM (sherpa-onnx), in a background isolate.
class SttEngine {
  SttEngine() {
    _rx.listen(_onMessage);
  }

  final ReceivePort _rx = ReceivePort();
  SendPort? _tx;
  Completer<void>? _ready;
  final _events = StreamController<SttEvent>.broadcast();

  bool get isReady => _tx != null && (_ready?.isCompleted ?? false);

  Stream<SttEvent> get events => _events.stream;

  /// Loads the models from [modelsDir] (copied from the APK assets).
  Future<void> init(String modelsDir, {int threads = 2}) async {
    if (_ready != null) return _ready!.future;
    final ready = Completer<void>();
    _ready = ready;
    await Isolate.spawn(_sttWorker, [
      _rx.sendPort,
      '$modelsDir/asr/model.int8.onnx',
      '$modelsDir/asr/tokens.txt',
      '$modelsDir/vad/silero_vad.onnx',
      threads,
    ], debugName: 'stt');
    return ready.future;
  }

  void _onMessage(dynamic msg) {
    if (msg is SendPort) {
      _tx = msg;
      return;
    }
    final m = msg as Map;
    switch (m['type']) {
      case 'ready':
        _ready?.complete();
      case 'error':
        final r = _ready;
        if (r != null && !r.isCompleted) {
          _ready = null;
          r.completeError(Exception(m['error']));
        }
      case 'speech':
        _events.add(SttSpeechStarted());
      case 'phrase':
        _events.add(SttPhrase(m['text'] as String));
      case 'flushed':
        _events.add(SttFlushed());
    }
  }

  /// Starts a new listening session.
  void begin({required double endSilence}) => _tx?.send({'cmd': 'begin', 'silence': endSilence});

  /// Feeds microphone audio (16 kHz mono PCM16 LE).
  void feed(Uint8List pcm16) => _tx?.send({'cmd': 'audio', 'pcm': TransferableTypedData.fromList([pcm16])});

  /// Recognizes whatever is buffered; ends with [SttFlushed].
  void flush() => _tx?.send({'cmd': 'flush'});
}

void _sttWorker(List<Object> args) {
  final toMain = args[0] as SendPort;
  final asrModel = args[1] as String;
  final asrTokens = args[2] as String;
  final vadModel = args[3] as String;
  final threads = args[4] as int;

  final rx = ReceivePort();
  toMain.send(rx.sendPort);

  late final so.OfflineRecognizer recognizer;
  late so.VoiceActivityDetector vad;
  const sampleRate = 16000;
  const window = 512;
  var vadSilence = -1.0;
  final pending = <double>[];
  var speechStarted = false;

  so.VoiceActivityDetector createVad(double silence) => so.VoiceActivityDetector(
        config: so.VadModelConfig(
          sileroVad: so.SileroVadModelConfig(
            model: vadModel,
            threshold: 0.5,
            minSilenceDuration: silence,
            minSpeechDuration: 0.25,
            windowSize: window,
            maxSpeechDuration: 30,
          ),
          sampleRate: sampleRate,
          numThreads: 1,
          debug: false,
        ),
        bufferSizeInSeconds: 60,
      );

  try {
    so.initBindings();
    recognizer = so.OfflineRecognizer(
      so.OfflineRecognizerConfig(
        model: so.OfflineModelConfig(
          nemoCtc: so.OfflineNemoEncDecCtcModelConfig(model: asrModel),
          tokens: asrTokens,
          numThreads: threads,
          debug: false,
        ),
      ),
    );
    vadSilence = 0.9;
    vad = createVad(vadSilence);
    toMain.send({'type': 'ready'});
  } catch (e) {
    toMain.send({'type': 'error', 'error': 'Не удалось загрузить распознавание речи: $e'});
    return;
  }

  String recognize(Float32List samples) {
    final stream = recognizer.createStream();
    try {
      stream.acceptWaveform(samples: samples, sampleRate: sampleRate);
      recognizer.decode(stream);
      return recognizer.getResult(stream).text.trim();
    } finally {
      stream.free();
    }
  }

  void drainSegments() {
    while (!vad.isEmpty()) {
      final segment = vad.front();
      vad.pop();
      toMain.send({'type': 'phrase', 'text': recognize(segment.samples)});
    }
  }

  rx.listen((dynamic msg) {
    final m = msg as Map;
    try {
      switch (m['cmd']) {
        case 'begin':
          final silence = (m['silence'] as num).toDouble();
          if (silence != vadSilence) {
            vad.free();
            vad = createVad(silence);
            vadSilence = silence;
          } else {
            vad.reset();
          }
          pending.clear();
          speechStarted = false;

        case 'audio':
          final bytes = (m['pcm'] as TransferableTypedData).materialize().asUint8List();
          final data = ByteData.sublistView(bytes);
          for (var i = 0; i + 1 < bytes.length; i += 2) {
            pending.add(data.getInt16(i, Endian.little) / 32768.0);
          }
          final v = vad;
          var offset = 0;
          while (pending.length - offset >= window) {
            v.acceptWaveform(Float32List.fromList(pending.sublist(offset, offset + window)));
            offset += window;
            final detected = v.isDetected();
            if (detected && !speechStarted) toMain.send({'type': 'speech'});
            speechStarted = detected;
            drainSegments();
          }
          if (offset > 0) pending.removeRange(0, offset);

        case 'flush':
          final v = vad;
          if (pending.isNotEmpty) {
            v.acceptWaveform(Float32List.fromList(pending));
            pending.clear();
          }
          v.flush();
          drainSegments();
          toMain.send({'type': 'flushed'});
      }
    } catch (e) {
      toMain.send({'type': 'phrase', 'text': ''});
      toMain.send({'type': 'flushed'});
    }
  });
}
