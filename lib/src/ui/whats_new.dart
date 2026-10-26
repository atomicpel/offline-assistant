import 'package:flutter/material.dart';

import '../changelog.dart';

Future<void> showWhatsNew(BuildContext context, List<ChangelogEntry> entries, String version) {
  return showDialog<void>(
    context: context,
    builder: (context) {
      final theme = Theme.of(context);
      return AlertDialog(
        title: Text(version.isEmpty ? 'Что нового' : 'Что нового в $version'),
        content: SizedBox(
          width: double.maxFinite,
          child: ListView(
            shrinkWrap: true,
            children: [
              for (final e in entries) ...[
                Padding(
                  padding: const EdgeInsets.only(top: 8, bottom: 4),
                  child: Text('1.0.${e.build} — ${e.title}', style: theme.textTheme.titleSmall),
                ),
                for (final item in e.items)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 3),
                    child: Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Text('•  '),
                        Expanded(child: Text(item)),
                      ],
                    ),
                  ),
              ],
            ],
          ),
        ),
        actions: [
          FilledButton(onPressed: () => Navigator.pop(context), child: const Text('Понятно')),
        ],
      );
    },
  );
}
