import 'package:flutter/foundation.dart';

/// Small in-app log so problems can be seen (and copied) without a computer.
class AppLog extends ChangeNotifier {
  AppLog._();

  static final AppLog instance = AppLog._();

  final List<String> _lines = [];

  List<String> get lines => List.unmodifiable(_lines);

  void add(String message) {
    final now = DateTime.now();
    String two(int v) => v.toString().padLeft(2, '0');
    final line = '${two(now.hour)}:${two(now.minute)}:${two(now.second)} $message';
    _lines.add(line);
    if (_lines.length > 400) _lines.removeRange(0, _lines.length - 400);
    debugPrint(line);
    notifyListeners();
  }

  void clear() {
    _lines.clear();
    notifyListeners();
  }

  String get text => _lines.join('\n');
}

void logMsg(String message) => AppLog.instance.add(message);
