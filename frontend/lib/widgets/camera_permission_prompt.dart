import 'package:flutter/material.dart';

import '../core/camera_access.dart';

/// Shown when the webcam could not be opened (permission refused, no camera, ...).
class CameraPermissionPrompt extends StatelessWidget {
  const CameraPermissionPrompt({super.key, required this.result, required this.onRetry});

  final CameraAccessResult result;
  final VoidCallback onRetry;

  String get _title {
    switch (result.state) {
      case CameraAccessState.denied:
        return 'Camera access was denied';
      case CameraAccessState.restricted:
        return 'Camera access is restricted on this device';
      case CameraAccessState.noCamera:
        return 'No camera found';
      default:
        return 'Could not open the camera';
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 460),
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(Icons.no_photography_outlined, size: 56, color: theme.colorScheme.error),
              const SizedBox(height: 16),
              Text(_title, style: theme.textTheme.titleLarge, textAlign: TextAlign.center),
              const SizedBox(height: 8),
              Text(CameraAccessService.settingsHint, textAlign: TextAlign.center),
              if (result.message != null) ...[
                const SizedBox(height: 8),
                Text(result.message!,
                    style: theme.textTheme.bodySmall?.copyWith(color: theme.hintColor),
                    textAlign: TextAlign.center),
              ],
              const SizedBox(height: 20),
              Wrap(
                spacing: 12,
                children: [
                  FilledButton.icon(
                      onPressed: onRetry,
                      icon: const Icon(Icons.refresh),
                      label: const Text('Try again')),
                  OutlinedButton.icon(
                      onPressed: CameraAccessService.openSystemPrivacySettings,
                      icon: const Icon(Icons.settings),
                      label: const Text('Open settings')),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }
}
