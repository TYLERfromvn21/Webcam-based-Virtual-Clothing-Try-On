import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';

import '../core/app_config.dart';
import '../core/camera_access.dart';
import '../models/garment.dart';
import '../services/backend_client.dart';
import '../services/frame_encoder.dart';

/// Owns the camera, the WebSocket stream and the wardrobe state.
class TryOnController extends ChangeNotifier {
  final BackendClient backend = BackendClient();

  CameraAccessResult? access;
  List<Garment> garments = [];
  String? topId;
  String? bottomId;
  Uint8List? latestFrame;
  double fps = 0;
  bool backendOnline = false;
  bool poseModelReady = true;
  String? error;

  /// Windows does not mirror the webcam natively; macOS/Linux already do (camera_desktop docs).
  bool mirrorOutput = Platform.isWindows;

  TryOnSocket? _socket;
  StreamSubscription<Uint8List>? _socketSub;
  bool _inFlight = false;
  DateTime _lastSent = DateTime.fromMillisecondsSinceEpoch(0);
  DateTime _fpsWindowStart = DateTime.now();
  int _fpsCount = 0;
  bool _disposed = false;

  CameraController? get camera => access?.controller;

  Future<void> start() async {
    error = null;
    final status = await backend.status();
    backendOnline = status != null;
    poseModelReady = (status?['pose_model'] as bool?) ?? false;
    notifyListeners();
    if (backendOnline) {
      await refreshGarments();
    } else {
      error = 'Backend is offline. Start it with: cd backend && python run.py';
    }
    await openCamera();
  }

  Future<void> refreshGarments() async {
    try {
      garments = await backend.fetchGarments();
    } catch (e) {
      error = e.toString();
    }
    notifyListeners();
  }

  /// Opens the webcam (shows the OS permission prompt) and starts streaming.
  Future<void> openCamera() async {
    await _stopStreaming();
    access = await CameraAccessService.open();
    notifyListeners();
    if (access!.isGranted && backendOnline) {
      await _startStreaming();
    }
  }

  Future<void> _startStreaming() async {
    try {
      _socket = backend.openTryOnSocket();
      await _socket!.ready;
      _socketSub = _socket!.frames.listen(_onProcessedFrame, onError: (_) {
        error = 'Lost connection to the backend.';
        notifyListeners();
      });
      await camera!.startImageStream(_onCameraImage);
    } catch (e) {
      error = 'Could not start streaming: $e';
      notifyListeners();
    }
  }

  Future<void> _stopStreaming() async {
    try {
      if (camera?.value.isStreamingImages ?? false) {
        await camera!.stopImageStream();
      }
    } catch (_) {}
    await _socketSub?.cancel();
    await _socket?.close();
    _socketSub = null;
    _socket = null;
    _inFlight = false;
    await camera?.dispose();
    access = null;
  }

  void _onCameraImage(CameraImage image) {
    final now = DateTime.now();
    if (_inFlight && now.difference(_lastSent) > AppConfig.responseTimeout) {
      _inFlight = false; // backend stalled: recover
    }
    if (_inFlight) return;
    if (now.difference(_lastSent).inMilliseconds < 1000 ~/ AppConfig.targetFps) return;
    _inFlight = true;
    _lastSent = now;
    FrameEncoder.encode(image,
            targetWidth: AppConfig.sendWidth, quality: AppConfig.jpegQuality)
        .then((jpeg) => _socket?.sendFrame(jpeg))
        .catchError((Object e) {
      _inFlight = false;
    });
  }

  void _onProcessedFrame(Uint8List jpeg) {
    if (_disposed) return;
    latestFrame = jpeg;
    _inFlight = false;
    _fpsCount++;
    final elapsed = DateTime.now().difference(_fpsWindowStart).inMilliseconds;
    if (elapsed >= 1000) {
      fps = _fpsCount * 1000 / elapsed;
      _fpsCount = 0;
      _fpsWindowStart = DateTime.now();
    }
    notifyListeners();
  }

  Future<void> selectGarment(Garment? garment, String category) async {
    if (category == 'top') {
      topId = garment?.id;
    } else {
      bottomId = garment?.id;
    }
    notifyListeners();
    await backend.selectGarments(topId: topId, bottomId: bottomId);
  }

  void toggleMirror() {
    mirrorOutput = !mirrorOutput;
    notifyListeners();
  }

  Future<void> deleteGarment(Garment g) async {
    await backend.deleteGarment(g.id);
    if (topId == g.id) topId = null;
    if (bottomId == g.id) bottomId = null;
    await backend.selectGarments(topId: topId, bottomId: bottomId);
    await refreshGarments();
  }

  @override
  void dispose() {
    _disposed = true;
    _stopStreaming();
    super.dispose();
  }
}
