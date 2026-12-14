//! Redis Hash スキーマ（設計書 4.5）のバイナリ・JSON シリアライザ／デシリアライザ。

use std::collections::HashMap;

use asciikai_core::{BoundingBox, CoreError, Embedding, PersonId, PersonRecord, Result};

use crate::fields;

/// `Embedding` を Little-Endian `f32` バイト列へエンコードする。
pub fn encode_embedding_le(embedding: &Embedding) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(embedding.0.len() * 4);
    for &v in &embedding.0 {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Little-Endian `f32` バイト列から `Embedding` をデコードする。
pub fn decode_embedding_le(bytes: &[u8]) -> Result<Embedding> {
    if bytes.len() % 4 != 0 {
        return Err(CoreError::Store(format!(
            "invalid embedding byte length {}: must be multiple of 4",
            bytes.len()
        )));
    }
    let mut vals = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(Embedding(vals))
}

/// `BoundingBox` を JSON 配列 `[x, y, width, height]` 文字列へエンコードする。
pub fn encode_bbox_json(bbox: BoundingBox) -> Result<String> {
    serde_json::to_string(&[bbox.x, bbox.y, bbox.width, bbox.height])
        .map_err(|e| CoreError::Store(format!("failed to serialize bbox: {e}")))
}

/// JSON 配列 `[x, y, width, height]` から `BoundingBox` をデコードする。
pub fn decode_bbox_json(raw: &[u8]) -> Result<BoundingBox> {
    let arr: [f32; 4] = serde_json::from_slice(raw)
        .map_err(|e| CoreError::Store(format!("failed to deserialize bbox JSON: {e}")))?;
    Ok(BoundingBox::new(arr[0], arr[1], arr[2], arr[3]))
}

/// `PersonRecord` を Redis `HSET` 用の `(field_name, bytes)` ペア一覧へ変換する。
pub fn encode_person_hash(record: &PersonRecord) -> Result<Vec<(&'static str, Vec<u8>)>> {
    let mut pairs = Vec::with_capacity(7);
    pairs.push((
        fields::FACE_EMBEDDING_AVG,
        encode_embedding_le(&record.face_embedding_avg),
    ));
    if let Some(body) = &record.body_embedding {
        pairs.push((fields::BODY_EMBEDDING, encode_embedding_le(body)));
    }
    pairs.push((
        fields::RELATIVE_HEIGHT,
        record.relative_height.to_string().into_bytes(),
    ));
    pairs.push((
        fields::BBOX_ASPECT_RATIO,
        record.bbox_aspect_ratio.to_string().into_bytes(),
    ));
    pairs.push((
        fields::LAST_SEEN_TS,
        record.last_seen_ts.to_string().into_bytes(),
    ));
    pairs.push((
        fields::LAST_BBOX,
        encode_bbox_json(record.last_bbox)?.into_bytes(),
    ));
    if let Some(png) = &record.tachie_png {
        pairs.push((fields::TACHIE_PNG, png.clone()));
    }
    Ok(pairs)
}

/// Redis `HGETALL` の結果マップから `PersonRecord` を復元する。
pub fn decode_person_hash(
    person_id: PersonId,
    map: &HashMap<String, Vec<u8>>,
) -> Result<Option<PersonRecord>> {
    if map.is_empty() {
        return Ok(None);
    }

    let face_bytes = map
        .get(fields::FACE_EMBEDDING_AVG)
        .ok_or_else(|| CoreError::Store("missing face_embedding_avg in Redis hash".to_string()))?;
    let face_embedding_avg = decode_embedding_le(face_bytes)?;

    let body_embedding = match map.get(fields::BODY_EMBEDDING) {
        Some(bytes) if !bytes.is_empty() => Some(decode_embedding_le(bytes)?),
        _ => None,
    };

    let relative_height = parse_f32_field(map, fields::RELATIVE_HEIGHT)?;
    let bbox_aspect_ratio = parse_f32_field(map, fields::BBOX_ASPECT_RATIO)?;
    let last_seen_ts = parse_i64_field(map, fields::LAST_SEEN_TS)?;

    let bbox_bytes = map
        .get(fields::LAST_BBOX)
        .ok_or_else(|| CoreError::Store("missing last_bbox in Redis hash".to_string()))?;
    let last_bbox = decode_bbox_json(bbox_bytes)?;

    let tachie_png = map
        .get(fields::TACHIE_PNG)
        .filter(|b| !b.is_empty())
        .cloned();

    Ok(Some(PersonRecord {
        person_id,
        face_embedding_avg,
        body_embedding,
        relative_height,
        bbox_aspect_ratio,
        last_seen_ts,
        last_bbox,
        tachie_png,
    }))
}

fn parse_f32_field(map: &HashMap<String, Vec<u8>>, key: &str) -> Result<f32> {
    let bytes = map
        .get(key)
        .ok_or_else(|| CoreError::Store(format!("missing {key} in Redis hash")))?;
    let s = std::str::from_utf8(bytes)
        .map_err(|e| CoreError::Store(format!("invalid UTF-8 for {key}: {e}")))?;
    s.parse::<f32>()
        .map_err(|e| CoreError::Store(format!("invalid f32 for {key}: {e}")))
}

fn parse_i64_field(map: &HashMap<String, Vec<u8>>, key: &str) -> Result<i64> {
    let bytes = map
        .get(key)
        .ok_or_else(|| CoreError::Store(format!("missing {key} in Redis hash")))?;
    let s = std::str::from_utf8(bytes)
        .map_err(|e| CoreError::Store(format!("invalid UTF-8 for {key}: {e}")))?;
    s.parse::<i64>()
        .map_err(|e| CoreError::Store(format!("invalid i64 for {key}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn person_hash_roundtrip_preserves_all_seven_fields() {
        let record = PersonRecord {
            person_id: PersonId::new("p-42"),
            face_embedding_avg: Embedding(vec![0.5, -0.25, 0.75, 0.125]),
            body_embedding: Some(Embedding(vec![0.1, 0.9])),
            relative_height: 0.62,
            bbox_aspect_ratio: 0.41,
            last_seen_ts: 1_765_700_000_000,
            last_bbox: BoundingBox::new(0.15, 0.20, 0.25, 0.62),
            tachie_png: Some(vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]),
        };

        let encoded = encode_person_hash(&record).unwrap();
        let map: HashMap<String, Vec<u8>> = encoded
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        let decoded = decode_person_hash(record.person_id.clone(), &map)
            .unwrap()
            .unwrap();
        assert_eq!(decoded, record);
    }
}
