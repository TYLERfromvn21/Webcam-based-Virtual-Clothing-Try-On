import 'package:flutter/material.dart';

import 'live_tryon_screen.dart';

class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      body: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 520),
          child: Padding(
            padding: const EdgeInsets.all(32),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Icon(Icons.checkroom, size: 48, color: theme.colorScheme.primary),
                const SizedBox(height: 16),
                Text('Virtual Try-On', style: theme.textTheme.headlineLarge),
                const SizedBox(height: 8),
                Text(
                  'Pick clothes from the wardrobe and see them on you through your webcam. '
                  'You can also add clothes from any photo.',
                  style: theme.textTheme.bodyLarge,
                ),
                const SizedBox(height: 8),
                Text(
                  'The first time you start, your computer will ask for permission to use the camera.',
                  style: theme.textTheme.bodyMedium?.copyWith(color: theme.hintColor),
                ),
                const SizedBox(height: 28),
                FilledButton.icon(
                  onPressed: () => Navigator.of(context).push(
                    MaterialPageRoute(builder: (_) => const LiveTryOnScreen()),
                  ),
                  icon: const Icon(Icons.videocam),
                  label: const Text('Start camera try-on'),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
