import 'dart:io';

import 'package:camera/camera.dart';
import 'package:url_launcher/url_launcher.dart';

/// Outcome of trying to open the webcam.
enum CameraAccessState { granted, denied, restricted, noCamera, error }

class CameraAccessResult {
  const CameraAccessResult(this.state, {this.controller, this.message});

  final CameraAccessState state;
  final CameraController? controller;
  final String? message;

  bool get isGranted => state == CameraAccessState.granted;
}

/// Opens the first available webcam.
///
/// The OS shows its own permission dialog the first time the camera is opened
/// (macOS and Windows). Linux has no runtime dialog. If the user refuses, the
/// camera plugin throws a [CameraException]; we translate it into a state the UI can show,
/// together with a button that opens the system privacy settings.
class CameraAccessService {
  static Future<CameraAccessResult> open() async {
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        return const CameraAccessResult(CameraAccessState.noCamera,
            message: 'No camera was found on this computer.');
      }
      final controller = CameraController(
        cameras.first,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.bgra8888,
      );
      try {
        await controller.initialize(); // triggers the OS permission prompt
      } catch (_) {
        try {
          await controller.dispose();
        } catch (_) {
          // Initialization may have failed before the platform opened the device.
        }
        rethrow;
      }
      return CameraAccessResult(CameraAccessState.granted,
          controller: controller);
    } on CameraException catch (e) {
      final code = e.code.toLowerCase();
      if (code.contains('restricted')) {
        return CameraAccessResult(CameraAccessState.restricted,
            message: e.description);
      }
      if (code.contains('denied') || code.contains('access')) {
        return CameraAccessResult(CameraAccessState.denied,
            message: e.description);
      }
      return CameraAccessResult(CameraAccessState.error,
          message: '${e.code}: ${e.description}');
    } catch (e) {
      return CameraAccessResult(CameraAccessState.error, message: e.toString());
    }
  }

  /// Opens the OS page where camera permission can be granted again.
  static Future<void> openSystemPrivacySettings() async {
    Uri? uri;
    if (Platform.isWindows) {
      uri = Uri.parse('ms-settings:privacy-webcam');
    } else if (Platform.isMacOS) {
      uri = Uri.parse(
          'x-apple.systempreferences:com.apple.preference.security?Privacy_Camera');
    }
    if (uri != null) {
      await launchUrl(uri);
    }
  }

  static String get settingsHint {
    if (Platform.isWindows) {
      return 'Settings > Privacy & security > Camera > allow desktop apps.';
    }
    if (Platform.isMacOS) {
      return 'System Settings > Privacy & Security > Camera > enable this app.';
    }
    return 'Check that your user can read /dev/video* (e.g. member of the "video" group).';
  }
}
