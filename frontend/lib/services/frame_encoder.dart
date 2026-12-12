import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:image/image.dart' as img;

class _EncodeRequest {
  _EncodeRequest(this.bytes, this.width, this.height, this.rowStride, this.bgra,
      this.targetWidth, this.quality);
  final Uint8List bytes;
  final int width;
  final int height;
  final int rowStride;
  final bool bgra;
  final int targetWidth;
  final int quality;
}

/// Runs in a background isolate so the UI thread never blocks.
Uint8List _encodeJpeg(_EncodeRequest r) {
  final src = img.Image.fromBytes(
    width: r.width,
    height: r.height,
    bytes: r.bytes.buffer,
    rowStride: r.rowStride,
    numChannels: 4,
    order: r.bgra ? img.ChannelOrder.bgra : img.ChannelOrder.rgba,
  );
  final scaled = r.width > r.targetWidth
      ? img.copyResize(src,
          width: r.targetWidth, interpolation: img.Interpolation.average)
      : src;
  return Uint8List.fromList(img.encodeJpg(scaled, quality: r.quality));
}

class FrameEncoder {
  /// Converts a desktop [CameraImage] (single packed BGRA/RGBA plane) to a JPEG.
  static Future<Uint8List> encode(CameraImage image,
      {required int targetWidth, required int quality}) {
    final group = image.format.group;
    if (image.planes.length != 1 ||
        (group != ImageFormatGroup.bgra8888 &&
            group != ImageFormatGroup.unknown)) {
      throw UnsupportedError('Unsupported camera format: $group');
    }
    final plane = image.planes.first;
    if (plane.bytesPerRow < image.width * 4 ||
        plane.bytes.length < plane.bytesPerRow * image.height) {
      throw UnsupportedError('Expected a packed 32-bit camera image.');
    }
    final request = _EncodeRequest(
      Uint8List.fromList(plane.bytes), // own buffer so .buffer has no offset
      image.width,
      image.height,
      plane.bytesPerRow,
      group == ImageFormatGroup.bgra8888,
      targetWidth,
      quality,
    );
    return compute(_encodeJpeg, request);
  }
}
