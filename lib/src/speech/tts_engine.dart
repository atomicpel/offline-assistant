import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:sherpa_onnx/sherpa_onnx.dart' as so;

class SynthAudio {
  SynthAudio(this.pcm16, this.sampleRate);

  final Uint8List pcm16; // mono PCM16 little-endian
  final int sampleRate;
}

/// Piper (VITS) speech synthesis via sherpa-onnx in a background isolate.
class PiperTts {
  PiperTts() {
    _rx.listen(_onMessage);
  }

  final ReceivePort _rx = ReceivePort();
  SendPort? _tx;
  Completer<void>? _ready;
  int _nextId = 0;
  final Map<int, Completer<SynthAudio>> _waiting = {};
  int sampleRate = 22050;

  bool get isReady => _ready?.isCompleted ?? false;

  Future<void> init(String modelsDir, {int threads = 2}) async {
    if (_ready != null) return _ready!.future;
    final ready = Completer<void>();
    _ready = ready;
    await Isolate.spawn(_ttsWorker, [
      _rx.sendPort,
      '$modelsDir/tts/voice.onnx',
      '$modelsDir/tts/tokens.txt',
      '$modelsDir/tts/espeak-ng-data',
      threads,
    ], debugName: 'tts');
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
        sampleRate = m['sampleRate'] as int;
        _ready?.complete();
      case 'error':
        final r = _ready;
        if (r != null && !r.isCompleted) {
          _ready = null;
          r.completeError(Exception(m['error']));
        }
      case 'audio':
        final c = _waiting.remove(m['id'] as int);
        final pcm = (m['pcm'] as TransferableTypedData).materialize().asUint8List();
        c?.complete(SynthAudio(pcm, m['sampleRate'] as int));
      case 'failed':
        _waiting.remove(m['id'] as int)?.completeError(Exception(m['error']));
    }
  }

  Future<SynthAudio> synth(String text, {double speed = 1.0}) {
    final tx = _tx;
    if (tx == null || !isReady) return Future.error(Exception('Синтез речи не готов'));
    final id = ++_nextId;
    final c = Completer<SynthAudio>();
    _waiting[id] = c;
    tx.send({'cmd': 'synth', 'id': id, 'text': text, 'speed': speed});
    return c.future;
  }
}

void _ttsWorker(List<Object> args) {
  final toMain = args[0] as SendPort;
  final model = args[1] as String;
  final tokens = args[2] as String;
  final dataDir = args[3] as String;
  final threads = args[4] as int;

  final rx = ReceivePort();
  toMain.send(rx.sendPort);

  late final so.OfflineTts tts;
  try {
    so.initBindings();
    tts = so.OfflineTts(
      so.OfflineTtsConfig(
        model: so.OfflineTtsModelConfig(
          vits: so.OfflineTtsVitsModelConfig(model: model, tokens: tokens, dataDir: dataDir),
          numThreads: threads,
          debug: false,
        ),
        maxNumSenetences: 1,
      ),
    );
    toMain.send({'type': 'ready', 'sampleRate': tts.sampleRate});
  } catch (e) {
    toMain.send({'type': 'error', 'error': 'Не удалось загрузить синтез речи: $e'});
    return;
  }

  rx.listen((dynamic msg) {
    final m = msg as Map;
    if (m['cmd'] != 'synth') return;
    final id = m['id'] as int;
    try {
      final audio = tts.generate(
        text: m['text'] as String,
        sid: 0,
        speed: (m['speed'] as num).toDouble(),
      );
      final samples = audio.samples;
      final bytes = Uint8List(samples.length * 2);
      final view = ByteData.sublistView(bytes);
      for (var i = 0; i < samples.length; i++) {
        var v = samples[i];
        if (v > 1) v = 1;
        if (v < -1) v = -1;
        view.setInt16(i * 2, (v * 32767).round(), Endian.little);
      }
      toMain.send({
        'type': 'audio',
        'id': id,
        'pcm': TransferableTypedData.fromList([bytes]),
        'sampleRate': audio.sampleRate,
      });
    } catch (e) {
      toMain.send({'type': 'failed', 'id': id, 'error': '$e'});
    }
  });
}
