// lib/image_picker_service.dart
import 'dart:io';
import 'package:image_picker/image_picker.dart';
import 'package:image/image.dart' as img;

class ImagePickerService {
  static final ImagePicker _picker = ImagePicker();

  /// Pick image from [source] and normalize to a JPEG file in system temp.
  /// Returns a File pointing to the normalized JPEG (or original file if decode fails).
  static Future<File?> pickImage({ImageSource source = ImageSource.gallery}) async {
    final pickedFile = await _picker.pickImage(
      source: source,
      maxWidth: 2048, // keep reasonable size but high enough for models
      maxHeight: 2048,
      imageQuality: 90,
    );
    if (pickedFile == null) return null;

    final File file = File(pickedFile.path);

    try {
      final bytes = await file.readAsBytes();
      final decoded = img.decodeImage(bytes);

      // If decode succeeds we re-encode to JPG to ensure a consistent layout/format.
      if (decoded != null) {
        final normalizedBytes = img.encodeJpg(decoded, quality: 90);

        final tmp = Directory.systemTemp;
        final outFile = File('${tmp.path}/normalized_${DateTime.now().millisecondsSinceEpoch}.jpg');
        await outFile.writeAsBytes(normalizedBytes, flush: true);
        return outFile;
      } else {
        // If decode failed, return original file — inference code will report a decode error.
        return file;
      }
    } catch (e) {
      // On any failure, just return the original file (we don't want to crash here).
      return file;
    }
  }

  static Future<File?> pickFromGallery() => pickImage(source: ImageSource.gallery);
  static Future<File?> pickFromCamera() => pickImage(source: ImageSource.camera);
}
