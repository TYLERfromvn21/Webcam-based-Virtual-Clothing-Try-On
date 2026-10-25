import 'package:flutter_test/flutter_test.dart';
import 'package:virtual_tryon/models/garment.dart';

void main() {
  test('Garment.fromJson builds an absolute image URL', () {
    final g = Garment.fromJson({
      'id': 'a',
      'name': 'Tee',
      'category': 'top',
      'image_url': '/assets/garments/a.png',
      'is_user': false,
    });
    expect(g.imageUrl, endsWith('/assets/garments/a.png'));
    expect(g.imageUrl.startsWith('http://'), isTrue);
  });
}
