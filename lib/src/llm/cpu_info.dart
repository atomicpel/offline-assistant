import 'dart:io';
import 'dart:math';

/// CPU cores of the phone and how many of them are fast ("big") cores.
///
/// llama.cpp splits every operation evenly between its threads and waits for
/// the slowest one, so threads on slow (efficiency) cores, or on cores that are
/// also busy with the UI and speech, slow everything down. The default is the
/// number of fast cores, keeping at least two cores free.
class CpuInfo {
  CpuInfo._(this.total, this.big, this.description);

  final int total;
  final int big;
  final String description;

  /// Threads for llama.cpp by default.
  int get defaultThreads {
    if (total <= 2) return 1;
    final limit = min(6, max(1, total - 2));
    return max(min(big, limit), min(2, limit));
  }

  /// Thread counts worth trying in the speed test.
  List<int> get candidates {
    final set = <int>{2, 3, 4, big, big + 1, min(6, total - 2), total};
    return set.where((n) => n >= 1 && n <= total).toList()..sort();
  }

  // MIDR "CPU part" values of ARM efficiency cores (Cortex-A35/A53/A55/A510/A520, Kryo silver).
  static const _littleParts = {0xd03, 0xd04, 0xd05, 0xd46, 0xd80, 0x801, 0x803, 0x805};

  static CpuInfo detect() {
    final n = Platform.numberOfProcessors;
    final capacity = List<int?>.filled(n, null);
    final freq = List<int?>.filled(n, null);
    final part = List<int?>.filled(n, null);

    for (var i = 0; i < n; i++) {
      capacity[i] = _readInt('/sys/devices/system/cpu/cpu$i/cpu_capacity');
      freq[i] = _readInt('/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq');
    }
    try {
      int? cpu;
      for (final line in File('/proc/cpuinfo').readAsLinesSync()) {
        final kv = line.split(':');
        if (kv.length < 2) continue;
        final key = kv[0].trim();
        final value = kv[1].trim();
        if (key == 'processor') cpu = int.tryParse(value);
        if (key == 'CPU part' && cpu != null && cpu < n) part[cpu] = int.tryParse(value);
      }
    } catch (_) {}

    final isBig = List<bool>.filled(n, true);
    // 1. Known efficiency cores by part number.
    for (var i = 0; i < n; i++) {
      final p = part[i];
      if (p != null && _littleParts.contains(p)) isBig[i] = false;
    }
    // 2. Among the rest, keep cores close to the fastest one (capacity, else max frequency).
    List<int?> metric = capacity.every((c) => c != null && c > 0) ? capacity : freq;
    if (metric.every((v) => v != null && v > 0)) {
      final top = [for (var i = 0; i < n; i++) if (isBig[i]) metric[i]!].fold<int>(0, max);
      for (var i = 0; i < n; i++) {
        if (isBig[i] && metric[i]! < top * 0.75) isBig[i] = false;
      }
    } else if (part.every((p) => p == null)) {
      // nothing known: assume half of the cores are fast
      for (var i = 0; i < n; i++) {
        isBig[i] = i >= n ~/ 2;
      }
    }

    var big = isBig.where((b) => b).length;
    if (big == 0) big = max(1, n ~/ 2);

    String fmt(List<int?> v) => v.map((e) => e?.toString() ?? '?').join(' ');
    final freqMhz = freq.map((f) => f == null ? null : f ~/ 1000).toList();
    final desc = 'ядер $n, быстрых $big; частоты, МГц: ${fmt(freqMhz)}'
        '${capacity.any((c) => c != null) ? '; производительность ядер: ${fmt(capacity)}' : ''}';
    return CpuInfo._(n, big, desc);
  }

  static int? _readInt(String path) {
    try {
      return int.tryParse(File(path).readAsStringSync().trim());
    } catch (_) {
      return null;
    }
  }
}
