import 'dart:async';

import 'package:flutter/services.dart';

/// Calls into the Android side (MainActivity.kt).
class NativeApi {
  NativeApi._();

  static final NativeApi instance = NativeApi._();

  static const _channel = MethodChannel('assistant/native');
  static const _eventsChannel = EventChannel('assistant/events');
  static const _audioChannel = EventChannel('assistant/audio');

  Stream<Map<String, dynamic>>? _events;
  Stream<Uint8List>? _audio;

  /// Triggers, asset copy progress, system TTS completion, capture errors.
  Stream<Map<String, dynamic>> get events => _events ??= _eventsChannel
      .receiveBroadcastStream()
      .map((e) => Map<String, dynamic>.from(e as Map))
      .asBroadcastStream();

  /// Microphone audio: 16 kHz mono PCM16 little-endian, ~100 ms per chunk.
  Stream<Uint8List> get audio => _audio ??=
      _audioChannel.receiveBroadcastStream().map((e) => e as Uint8List).asBroadcastStream();

  Future<T?> _call<T>(String method, [Map<String, Object?>? args]) =>
      _channel.invokeMethod<T>(method, args);

  Future<Map<String, dynamic>> getInfo() async =>
      Map<String, dynamic>.from((await _call<Map>('getInfo'))!);

  Future<Map<String, dynamic>?> takeTrigger() async {
    final r = await _call<Map>('takeTrigger');
    return r == null ? null : Map<String, dynamic>.from(r);
  }

  Future<String> prepareAssets() async => (await _call<String>('prepareAssets'))!;

  Future<bool> hasMicPermission() async => (await _call<bool>('hasMicPermission')) ?? false;

  Future<bool> requestMicPermission() async =>
      (await _call<bool>('requestMicPermission')) ?? false;

  Future<Map<String, dynamic>?> pickModel() async {
    final r = await _call<Map>('pickModel');
    return r == null ? null : Map<String, dynamic>.from(r);
  }

  Future<Map<String, dynamic>?> modelFileInfo(String uri) async {
    final r = await _call<Map>('modelFileInfo', {'uri': uri});
    return r == null ? null : Map<String, dynamic>.from(r);
  }

  Future<int> openModelFd(String uri) async => (await _call<int>('openModelFd', {'uri': uri}))!;

  /// Copies the model into the app's private storage; progress comes as 'copy' events.
  Future<String> copyModel(String uri, String name, {String folder = 'llm'}) async =>
      (await _call<String>('copyModel', {'uri': uri, 'name': name, 'folder': folder}))!;

  Future<void> cancelCopy() => _call<void>('cancelCopy');

  /// Deletes a file inside the app's own folder.
  Future<bool> deleteFile(String path) async => (await _call<bool>('deleteFile', {'path': path})) ?? false;

  /// Returns true if the Bluetooth headset microphone is used.
  Future<bool> startCapture({required bool preferBluetooth}) async {
    final r = await _call<Map>('startCapture', {'preferBluetooth': preferBluetooth});
    return (r?['bluetooth'] as bool?) ?? false;
  }

  Future<void> stopCapture() => _call<void>('stopCapture');

  Future<bool> bluetoothHeadset() async => (await _call<bool>('bluetoothHeadset')) ?? false;

  Future<void> playerBegin(int sampleRate) => _call<void>('playerBegin', {'sampleRate': sampleRate});

  Future<void> playerWrite(Uint8List pcm) => _call<void>('playerWrite', {'pcm': pcm});

  /// Completes when everything written so far has been played.
  Future<void> playerFinish() => _call<void>('playerFinish');

  Future<void> playerStop() => _call<void>('playerStop');

  Future<(bool, String)> ttsInit() async {
    final r = await _call<Map>('ttsInit');
    return ((r?['ok'] as bool?) ?? false, (r?['message'] as String?) ?? '');
  }

  Future<bool> ttsSpeak(String text, String id, double rate) async =>
      (await _call<bool>('ttsSpeak', {'text': text, 'id': id, 'rate': rate})) ?? false;

  Future<void> ttsStop() => _call<void>('ttsStop');

  Future<void> beep(String kind) => _call<void>('beep', {'kind': kind});

  Future<void> setSessionActive(bool active) => _call<void>('setSessionActive', {'active': active});

  Future<bool> openAssistantSettings() async =>
      (await _call<bool>('openAssistantSettings')) ?? false;

  Future<void> openAppSettings() => _call<void>('openAppSettings');

  Future<bool> isDefaultAssistant() async => (await _call<bool>('isDefaultAssistant')) ?? false;

  Future<void> moveToBack() => _call<void>('moveToBack');
}
