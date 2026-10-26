import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../app_log.dart';

class LogPage extends StatelessWidget {
  const LogPage({super.key});

  @override
  Widget build(BuildContext context) {
    final log = AppLog.instance;
    return AnimatedBuilder(
      animation: log,
      builder: (context, _) => Scaffold(
        appBar: AppBar(
          title: const Text('Журнал'),
          actions: [
            IconButton(
              tooltip: 'Скопировать',
              icon: const Icon(Icons.copy_all_outlined),
              onPressed: () async {
                await Clipboard.setData(ClipboardData(text: log.text));
                if (context.mounted) {
                  ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Журнал скопирован')));
                }
              },
            ),
            IconButton(tooltip: 'Очистить', icon: const Icon(Icons.delete_outline), onPressed: log.clear),
          ],
        ),
        body: log.lines.isEmpty
            ? const Center(child: Text('Пока пусто'))
            : SafeArea(top: false, child: ListView.builder(
                padding: const EdgeInsets.all(12),
                itemCount: log.lines.length,
                itemBuilder: (context, i) => Padding(
                  padding: const EdgeInsets.symmetric(vertical: 2),
                  child: SelectableText(
                    log.lines[i],
                    style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
                  ),
                ),
              )),
      ),
    );
  }
}
