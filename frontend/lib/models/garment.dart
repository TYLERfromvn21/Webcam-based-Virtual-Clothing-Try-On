import '../core/app_config.dart';

class Garment {
  const Garment({
    required this.id,
    required this.name,
    required this.category,
    required this.imageUrl,
    required this.isUser,
  });

  final String id;
  final String name;
  final String category; // "top" or "bottom"
  final String imageUrl; // absolute URL served by the backend
  final bool isUser;

  factory Garment.fromJson(Map<String, dynamic> json) => Garment(
        id: json['id'] as String,
        name: json['name'] as String,
        category: json['category'] as String,
        imageUrl: '${AppConfig.httpBase}${json['image_url']}',
        isUser: (json['is_user'] as bool?) ?? false,
      );
}
