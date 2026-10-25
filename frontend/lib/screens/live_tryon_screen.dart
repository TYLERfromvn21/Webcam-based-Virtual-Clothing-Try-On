import 'dart:math' as math;

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../state/tryon_controller.dart';
import '../widgets/camera_permission_prompt.dart';
import '../widgets/garment_gallery.dart';
import 'upload_garment_screen.dart';

class LiveTryOnScreen extends StatefulWidget {
  const LiveTryOnScreen({super.key});

  @override
  State<LiveTryOnScreen> createState() => _LiveTryOnScreenState();
}

class _LiveTryOnScreenState extends State<LiveTryOnScreen> {
  @override
  void initState() {
    super.initState();
    // Triggers the OS camera permission prompt on first use.
    WidgetsBinding.instance.addPostFrameCallback((_) => context.read<TryOnController>().start());
  }

  @override
  Widget build(BuildContext context) {
    final c = context.watch<TryOnController>();
    return Scaffold(
      appBar: AppBar(
        title: const Text('Try-On'),
        actions: [
          Center(
            child: Padding(
              padding: const EdgeInsets.only(right: 8),
              child: Text(c.fps > 0 ? '${c.fps.toStringAsFixed(1)} fps' : ''),
            ),
          ),
          IconButton(
            tooltip: 'Mirror view',
            icon: Icon(Icons.flip, color: c.mirrorOutput ? Theme.of(context).colorScheme.primary : null),
            onPressed: c.toggleMirror,
          ),
          IconButton(
            tooltip: 'Add clothes from a photo',
            icon: const Icon(Icons.add_photo_alternate_outlined),
            onPressed: () async {
              await Navigator.of(context)
                  .push(MaterialPageRoute(builder: (_) => const UploadGarmentScreen()));
              if (context.mounted) context.read<TryOnController>().refreshGarments();
            },
          ),
        ],
      ),
      body: Row(
        children: [
          Expanded(child: _CameraArea(controller: c)),
          const VerticalDivider(width: 1),
          const SizedBox(width: 300, child: GarmentGallery()),
        ],
      ),
    );
  }
}

class _CameraArea extends StatelessWidget {
  const _CameraArea({required this.controller});
  final TryOnController controller;

  @override
  Widget build(BuildContext context) {
    final access = controller.access;
    if (access == null) {
      return const Center(child: CircularProgressIndicator());
    }
    if (!access.isGranted) {
      return CameraPermissionPrompt(result: access, onRetry: controller.openCamera);
    }
    Widget view;
    if (controller.latestFrame != null) {
      view = Image.memory(controller.latestFrame!, gaplessPlayback: true, fit: BoxFit.contain);
    } else {
      view = CameraPreview(controller.camera!); // shown until the first processed frame arrives
    }
    if (controller.mirrorOutput) {
      view = Transform(alignment: Alignment.center, transform: Matrix4.rotationY(math.pi), child: view);
    }
    return Stack(
      fit: StackFit.expand,
      children: [
        ColoredBox(color: Colors.black, child: Center(child: view)),
        if (controller.error != null)
          Positioned(
            left: 16,
            right: 16,
            top: 16,
            child: Card(
              color: Theme.of(context).colorScheme.errorContainer,
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Text(controller.error!),
              ),
            ),
          ),
        if (controller.backendOnline && !controller.poseModelReady)
          const Positioned(
            left: 16,
            right: 16,
            bottom: 16,
            child: Card(
              child: Padding(
                padding: EdgeInsets.all(12),
                child: Text('Pose model missing. Run: python scripts/download_models.py'),
              ),
            ),
          ),
      ],
    );
  }
}
