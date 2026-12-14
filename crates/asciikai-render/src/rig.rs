//! 純粋 Rust による 2D 骨格リグおよび逆 Linear Blend Skinning (LBS) 変形モジュール。
//!
//! - 頭部（顔・髪）は首ピボット周りの **剛体回転（Rigid Head）** として保護し、
//!   体幹・肩・腕ボーンからの引きつりや等身差による歪みを完全に排除する。
//! - 体幹・両腕・両脚は立ち絵の基準骨格 (`rest_pose`) とカメラのリアルタイム骨格 (`live_pose`) の
//!   関節角度差（Forward Kinematics）から 9 ボーンの逆 LBS を算出し、滑らかに追従させる。

use std::f32::consts::{PI, TAU};

use asciikai_core::{PersonPose, kp};

/// 2D リグが扱う総ボーン数（頭 1 + 体幹 1 + 左右上腕/前腕 4 + 左右大腿/下腿 4）。
pub const BONE_COUNT: usize = 10;

/// 体幹・四肢の逆 LBS に用いる非頭部ボーン数。
const BODY_BONE_COUNT: usize = BONE_COUNT - 1;

/// リアルタイム骨格キーポイントを採用する最小信頼度。
const MIN_KP_CONF: f32 = 0.30;

/// 2D 剛体変換（原点移動＋回転）。
#[derive(Debug, Clone, Copy)]
struct Rigid2D {
    rest_pivot: [f32; 2],
    posed_pivot: [f32; 2],
    cos_a: f32,
    sin_a: f32,
}

impl Rigid2D {
    fn from_pivot_rotation(rest_pivot: [f32; 2], posed_pivot: [f32; 2], angle: f32) -> Self {
        Self {
            rest_pivot,
            posed_pivot,
            cos_a: angle.cos(),
            sin_a: angle.sin(),
        }
    }

    /// 基準空間の点をポーズ済み空間へ順変換する。
    #[inline]
    fn apply(&self, pt: [f32; 2]) -> [f32; 2] {
        let dx = pt[0] - self.rest_pivot[0];
        let dy = pt[1] - self.rest_pivot[1];
        [
            self.posed_pivot[0] + dx * self.cos_a - dy * self.sin_a,
            self.posed_pivot[1] + dx * self.sin_a + dy * self.cos_a,
        ]
    }

    /// ポーズ済み空間の点を基準空間へ逆変換する。
    #[inline]
    fn apply_inverse(&self, pt: [f32; 2]) -> [f32; 2] {
        let dx = pt[0] - self.posed_pivot[0];
        let dy = pt[1] - self.posed_pivot[1];
        // 逆回転 (-angle): cos(-a) = cos_a, sin(-a) = -sin_a
        [
            self.rest_pivot[0] + dx * self.cos_a + dy * self.sin_a,
            self.rest_pivot[1] - dx * self.sin_a + dy * self.cos_a,
        ]
    }
}

/// 1 本の 2D ボーン（ポーズ済み線分と逆変換・スキニング重みパラメータ）。
#[derive(Debug, Clone, Copy)]
struct RigBone {
    posed_start: [f32; 2],
    posed_end: [f32; 2],
    xform: Rigid2D,
    /// 距離減衰の柔らかさ（等方座標系での半径）。
    softness: f32,
    /// ボーン間の相対影響度。
    strength: f32,
}

/// 10 ボーン構成の 2D ポーズリグ（剛体頭部保護＋体幹・四肢逆 LBS）。
///
/// すべての回転・距離計算は立ち絵の縦横比 `aspect = trim_w / trim_h` を補正した
/// 等方 2D 空間 `(u * aspect, v)` で行うため、回転時にシアー歪みが生じない。
#[derive(Debug, Clone)]
pub struct PoseRig2D {
    aspect: f32,
    /// 基準空間（等方座標）における首ピボット位置（頭部剛体マスクの基準線）。
    rest_neck: [f32; 2],
    /// 頭部専用の剛体ボーン。
    head_bone: RigBone,
    /// 体幹・両腕・両脚の 9 ボーン（逆 LBS 対象）。
    body_bones: [RigBone; BODY_BONE_COUNT],
}

impl PoseRig2D {
    /// 立ち絵の基準骨格 (`rest_local`) と現在フレームの骨格 (`live_local`) から
    /// 2D 骨格リグを構築する（両骨格ともに立ち絵トリミング済み `[0..1]` ローカル座標系）。
    pub fn from_poses(
        rest_local: &PersonPose,
        live_local: &PersonPose,
        sprite_aspect: f32,
        frame_index: u64,
    ) -> Self {
        let aspect = sprite_aspect.clamp(0.2, 4.0);
        let to_iso = |x: f32, y: f32| -> [f32; 2] { [x * aspect, y] };

        // 1. 基準骨格の主要関節を等方空間へ変換
        let rest_kp = |idx: usize| -> [f32; 2] {
            let p = rest_local.keypoints[idx];
            to_iso(p.x, p.y)
        };
        let rest_ls = rest_kp(kp::LEFT_SHOULDER);
        let rest_rs = rest_kp(kp::RIGHT_SHOULDER);
        let rest_lh = rest_kp(kp::LEFT_HIP);
        let rest_rh = rest_kp(kp::RIGHT_HIP);
        let rest_shoulder_mid = mid(rest_ls, rest_rs);
        let rest_hip_mid = mid(rest_lh, rest_rh);
        let rest_nose = rest_kp(kp::NOSE);
        let rest_le = rest_kp(kp::LEFT_ELBOW);
        let rest_lw = rest_kp(kp::LEFT_WRIST);
        let rest_re = rest_kp(kp::RIGHT_ELBOW);
        let rest_rw = rest_kp(kp::RIGHT_WRIST);
        let rest_lk = rest_kp(kp::LEFT_KNEE);
        let rest_la = rest_kp(kp::LEFT_ANKLE);
        let rest_rk = rest_kp(kp::RIGHT_KNEE);
        let rest_ra = rest_kp(kp::RIGHT_ANKLE);

        let live_kp = |idx: usize| -> Option<[f32; 2]> {
            live_local.get(idx, MIN_KP_CONF).map(|(x, y)| to_iso(x, y))
        };

        // 2. 体幹（Torso）: 実写とアニメ等身差による不要な並進ズレを入れず、
        //    純粋な傾き（垂直・水平基準）と全体に均一な微小呼吸のみ適用する。
        let live_shoulder_mid = match (live_kp(kp::LEFT_SHOULDER), live_kp(kp::RIGHT_SHOULDER)) {
            (Some(l), Some(r)) => Some(mid(l, r)),
            _ => None,
        };
        let live_hip_mid = match (live_kp(kp::LEFT_HIP), live_kp(kp::RIGHT_HIP)) {
            (Some(l), Some(r)) => Some(mid(l, r)),
            _ => None,
        };

        let torso_angle = match (live_shoulder_mid, live_hip_mid) {
            (Some(ls_m), Some(lh_m)) => {
                // 上向きベクトル (0, -1) からの傾き角
                angle_delta([0.0, -1.0], sub(ls_m, lh_m))
                    .unwrap_or(0.0)
                    .clamp(-0.35, 0.35)
            }
            _ => match (live_kp(kp::LEFT_SHOULDER), live_kp(kp::RIGHT_SHOULDER)) {
                (Some(l), Some(r)) => horizontal_roll_angle(l, r)
                    .unwrap_or(0.0)
                    .clamp(-0.28, 0.28),
                _ => 0.0,
            },
        };

        let breathe_y = if frame_index > 0 {
            (frame_index as f32 * 0.07).sin() * 0.003
        } else {
            0.0
        };
        let posed_hip_mid = add(rest_hip_mid, [0.0, breathe_y]);
        let torso_xform = Rigid2D::from_pivot_rotation(rest_hip_mid, posed_hip_mid, torso_angle);
        let posed_shoulder_mid = torso_xform.apply(rest_shoulder_mid);

        // 3. 頭部（Head）: 正面水平基準で目ライン（フォールバック: 耳ライン）から純粋なロール角を算出。
        //    首の付け根をピボットに完全剛体として回転させ、等身差による並進ズレは一切加えない。
        let rest_neck = lerp(rest_shoulder_mid, rest_nose, 0.22);
        let rest_head_tip = [rest_neck[0], (rest_neck[1] - 0.34).min(0.02)];

        let raw_head_roll = match (live_kp(kp::LEFT_EYE), live_kp(kp::RIGHT_EYE)) {
            (Some(le), Some(re)) => horizontal_roll_angle(le, re),
            _ => match (live_kp(kp::LEFT_EAR), live_kp(kp::RIGHT_EAR)) {
                (Some(la), Some(ra)) => horizontal_roll_angle(la, ra),
                _ => None,
            },
        };
        let head_angle = match raw_head_roll {
            Some(roll) => {
                let rel = wrap_angle(roll - torso_angle).clamp(-0.55, 0.55);
                (torso_angle + rel).clamp(-0.68, 0.68)
            }
            None => torso_angle,
        };

        let posed_neck = torso_xform.apply(rest_neck);
        let head_xform = Rigid2D::from_pivot_rotation(rest_neck, posed_neck, head_angle);
        let posed_head_tip = head_xform.apply(rest_head_tip);

        // 4. 4 本の四肢 2 ボーンチェーン（FK: 関節角度を適用し立ち絵の比率を維持）
        let (l_upper, l_fore) = build_limb_chain(LimbChainInput {
            rest_a: rest_ls,
            rest_b: rest_le,
            rest_c: rest_lw,
            live_a: live_kp(kp::LEFT_SHOULDER),
            live_b: live_kp(kp::LEFT_ELBOW),
            live_c: live_kp(kp::LEFT_WRIST),
            torso_xform,
            torso_angle,
            max_upper_rad: 2.85,
            max_rel_lower_rad: 2.65,
            softness_upper: 0.045,
            softness_lower: 0.040,
        });
        let (r_upper, r_fore) = build_limb_chain(LimbChainInput {
            rest_a: rest_rs,
            rest_b: rest_re,
            rest_c: rest_rw,
            live_a: live_kp(kp::RIGHT_SHOULDER),
            live_b: live_kp(kp::RIGHT_ELBOW),
            live_c: live_kp(kp::RIGHT_WRIST),
            torso_xform,
            torso_angle,
            max_upper_rad: 2.85,
            max_rel_lower_rad: 2.65,
            softness_upper: 0.045,
            softness_lower: 0.040,
        });
        let (l_thigh, l_shin) = build_limb_chain(LimbChainInput {
            rest_a: rest_lh,
            rest_b: rest_lk,
            rest_c: rest_la,
            live_a: live_kp(kp::LEFT_HIP),
            live_b: live_kp(kp::LEFT_KNEE),
            live_c: live_kp(kp::LEFT_ANKLE),
            torso_xform,
            torso_angle,
            max_upper_rad: 1.40,
            max_rel_lower_rad: 2.10,
            softness_upper: 0.058,
            softness_lower: 0.052,
        });
        let (r_thigh, r_shin) = build_limb_chain(LimbChainInput {
            rest_a: rest_rh,
            rest_b: rest_rk,
            rest_c: rest_ra,
            live_a: live_kp(kp::RIGHT_HIP),
            live_b: live_kp(kp::RIGHT_KNEE),
            live_c: live_kp(kp::RIGHT_ANKLE),
            torso_xform,
            torso_angle,
            max_upper_rad: 1.40,
            max_rel_lower_rad: 2.10,
            softness_upper: 0.058,
            softness_lower: 0.052,
        });

        let torso_bone = RigBone {
            posed_start: posed_hip_mid,
            posed_end: posed_shoulder_mid,
            xform: torso_xform,
            softness: 0.085,
            strength: 1.65,
        };
        let head_bone = RigBone {
            posed_start: posed_neck,
            posed_end: posed_head_tip,
            xform: head_xform,
            softness: 0.085,
            strength: 1.60,
        };

        Self {
            aspect,
            rest_neck,
            head_bone,
            body_bones: [
                torso_bone, l_upper, l_fore, r_upper, r_fore, l_thigh, l_shin, r_thigh, r_shin,
            ],
        }
    }

    /// ポーズ適用後の立ち絵が占めうるローカル UV 外接範囲 `(min_u, min_v, max_u, max_v)` を返す。
    ///
    /// 腕を頭上や横に大きく挙げた際に、元のバウンディングボックス境界でクリップされるのを防ぐ。
    pub fn posed_uv_bounds(&self) -> (f32, f32, f32, f32) {
        let mut min_u = 0.0_f32;
        let mut min_v = 0.0_f32;
        let mut max_u = 1.0_f32;
        let mut max_v = 1.0_f32;

        let pad_u = 0.16_f32;
        let pad_v = 0.12_f32;
        for bone in std::iter::once(&self.head_bone).chain(self.body_bones.iter()) {
            for pt in [bone.posed_start, bone.posed_end] {
                let u = pt[0] / self.aspect;
                let v = pt[1];
                min_u = min_u.min(u - pad_u);
                max_u = max_u.max(u + pad_u);
                min_v = min_v.min(v - pad_v);
                max_v = max_v.max(v + pad_v);
            }
        }
        (min_u, min_v, max_u, max_v)
    }

    /// ポーズ済みローカル UV `(u, v)` に対応する基準立ち絵上のサンプリング UV `(src_u, src_v)` を求める。
    ///
    /// - 頭部領域（首ピボットより上で頭幅内）は `head_bone` のみで 100% 剛体逆変換し、顔の歪みを防ぐ。
    /// - 首元のごく狭い帯域で体幹・四肢の 9 ボーン逆 LBS へ滑らかに接続する。
    #[inline]
    pub fn inverse_skin(&self, u: f32, v: f32) -> (f32, f32) {
        let p = [u * self.aspect, v];
        let p_head = self.head_bone.xform.apply_inverse(p);

        // 基準空間で首より上かつ頭部の横幅内なら剛体マスク = 1.0（顔・髪を完全に保護）
        // 頭部外側の余白（|u - 0.5| >= 0.34）では 0.0 となり、横に挙げた腕を妨げない
        let y_factor = smoothstep(
            self.rest_neck[1] + 0.020,
            self.rest_neck[1] - 0.015,
            p_head[1],
        );
        let x_dist = (p_head[0] - self.rest_neck[0]).abs();
        let x_factor = smoothstep(0.34 * self.aspect, 0.26 * self.aspect, x_dist);
        let head_mask = y_factor * x_factor;

        if head_mask >= 0.999 {
            return (p_head[0] / self.aspect, p_head[1]);
        }

        let mut sum_x = 0.0_f32;
        let mut sum_y = 0.0_f32;
        let mut sum_w = 0.0_f32;

        for bone in &self.body_bones {
            let d2 = dist_sq_to_segment(p, bone.posed_start, bone.posed_end);
            let denom = d2 + bone.softness * bone.softness;
            let w = bone.strength / (denom * denom);
            let inv = bone.xform.apply_inverse(p);
            sum_x += inv[0] * w;
            sum_y += inv[1] * w;
            sum_w += w;
        }

        let p_body = if sum_w <= f32::EPSILON {
            p
        } else {
            let inv_w = 1.0 / sum_w;
            [sum_x * inv_w, sum_y * inv_w]
        };

        let blended = lerp(p_body, p_head, head_mask);
        (blended[0] / self.aspect, blended[1])
    }
}

struct LimbChainInput {
    rest_a: [f32; 2],
    rest_b: [f32; 2],
    rest_c: [f32; 2],
    live_a: Option<[f32; 2]>,
    live_b: Option<[f32; 2]>,
    live_c: Option<[f32; 2]>,
    torso_xform: Rigid2D,
    torso_angle: f32,
    max_upper_rad: f32,
    max_rel_lower_rad: f32,
    softness_upper: f32,
    softness_lower: f32,
}

fn build_limb_chain(input: LimbChainInput) -> (RigBone, RigBone) {
    let posed_a = input.torso_xform.apply(input.rest_a);

    let upper_angle = match (input.live_a, input.live_b) {
        (Some(la), Some(lb)) => angle_delta(sub(input.rest_b, input.rest_a), sub(lb, la))
            .map(|a| a.clamp(-input.max_upper_rad, input.max_upper_rad))
            .unwrap_or(input.torso_angle),
        _ => input.torso_angle,
    };
    let upper_xform = Rigid2D::from_pivot_rotation(input.rest_a, posed_a, upper_angle);
    let posed_b = upper_xform.apply(input.rest_b);

    let lower_angle = match (input.live_b, input.live_c) {
        (Some(lb), Some(lc)) => angle_delta(sub(input.rest_c, input.rest_b), sub(lc, lb))
            .map(|raw| {
                let rel = wrap_angle(raw - upper_angle)
                    .clamp(-input.max_rel_lower_rad, input.max_rel_lower_rad);
                upper_angle + rel
            })
            .unwrap_or(upper_angle),
        _ => upper_angle,
    };
    let lower_xform = Rigid2D::from_pivot_rotation(input.rest_b, posed_b, lower_angle);
    let posed_c = lower_xform.apply(input.rest_c);

    let upper_bone = RigBone {
        posed_start: posed_a,
        posed_end: posed_b,
        xform: upper_xform,
        softness: input.softness_upper,
        strength: 1.15,
    };
    let lower_bone = RigBone {
        posed_start: posed_b,
        posed_end: posed_c,
        xform: lower_xform,
        softness: input.softness_lower,
        strength: 1.05,
    };
    (upper_bone, lower_bone)
}

/// 左右ペア点 `(left, right)` の水平からのロール角を算出する。
///
/// カメラの鏡像反転有無によらず常に画面左→右ベクトルとして正規化するため、
/// 180° 反転バグを起こさず視覚的な傾き角をそのまま得られる。
fn horizontal_roll_angle(a: [f32; 2], b: [f32; 2]) -> Option<f32> {
    let mut v = sub(a, b);
    if v[0] < 0.0 {
        v = [-v[0], -v[1]];
    }
    if v[0] * v[0] + v[1] * v[1] < 1e-6 {
        return None;
    }
    Some(v[1].atan2(v[0]))
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() <= f32::EPSILON {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn add(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn mid(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
}

#[inline]
fn lerp(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

#[inline]
fn wrap_angle(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

fn angle_delta(rest_vec: [f32; 2], live_vec: [f32; 2]) -> Option<f32> {
    let r_len2 = rest_vec[0] * rest_vec[0] + rest_vec[1] * rest_vec[1];
    let l_len2 = live_vec[0] * live_vec[0] + live_vec[1] * live_vec[1];
    if r_len2 < 1e-6 || l_len2 < 1e-6 {
        return None;
    }
    let ra = rest_vec[1].atan2(rest_vec[0]);
    let la = live_vec[1].atan2(live_vec[0]);
    Some(wrap_angle(la - ra))
}

#[inline]
fn dist_sq_to_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let ab = sub(b, a);
    let ap = sub(p, a);
    let len2 = ab[0] * ab[0] + ab[1] * ab[1];
    if len2 <= 1e-8 {
        return ap[0] * ap[0] + ap[1] * ap[1];
    }
    let t = ((ap[0] * ab[0] + ap[1] * ab[1]) / len2).clamp(0.0, 1.0);
    let cx = a[0] + ab[0] * t;
    let cy = a[1] + ab[1] * t;
    let dx = p[0] - cx;
    let dy = p[1] - cy;
    dx * dx + dy * dy
}

#[cfg(test)]
mod tests {
    use super::*;
    use asciikai_core::Keypoint2D;

    #[test]
    fn identical_rest_and_live_pose_is_identity() {
        let rest = PersonPose::default_a_pose_local();
        let rig = PoseRig2D::from_poses(&rest, &rest, 0.55, 0);

        for (u, v) in [(0.5, 0.14), (0.5, 0.35), (0.76, 0.46), (0.38, 0.78)] {
            let (su, sv) = rig.inverse_skin(u, v);
            assert!((su - u).abs() < 1e-4, "u mismatch at ({u},{v}): got {su}");
            assert!((sv - v).abs() < 1e-4, "v mismatch at ({u},{v}): got {sv}");
        }
    }

    #[test]
    fn head_pixels_transform_as_pure_rigid_body_without_distortion() {
        let rest = PersonPose::default_a_pose_local();
        let mut live = rest;
        // 頭を 22° 傾ける（体幹は直立のまま）
        let theta = 22.0_f32.to_radians();
        let dx = 0.08 * theta.cos();
        let dy = 0.08 * theta.sin();
        live.keypoints[kp::LEFT_EYE] = Keypoint2D::new(0.50 + dx, 0.18 + dy, 0.95);
        live.keypoints[kp::RIGHT_EYE] = Keypoint2D::new(0.50 - dx, 0.18 - dy, 0.95);

        let aspect = 0.55;
        let rig = PoseRig2D::from_poses(&rest, &live, aspect, 0);

        // 顔上の 4 点（額・左目・右目・顎）の相互距離が剛体変換として厳密に保たれること
        let posed_pts = [
            rig.head_bone.xform.apply([0.50 * aspect, 0.10]),
            rig.head_bone.xform.apply([0.42 * aspect, 0.18]),
            rig.head_bone.xform.apply([0.58 * aspect, 0.18]),
            rig.head_bone.xform.apply([0.50 * aspect, 0.27]),
        ];
        let rest_pts: Vec<[f32; 2]> = posed_pts
            .iter()
            .map(|p| {
                let (su, sv) = rig.inverse_skin(p[0] / aspect, p[1]);
                [su * aspect, sv]
            })
            .collect();

        let orig = [
            [0.50 * aspect, 0.10],
            [0.42 * aspect, 0.18],
            [0.58 * aspect, 0.18],
            [0.50 * aspect, 0.27],
        ];
        for (a, b) in rest_pts.iter().zip(orig.iter()) {
            let err = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
            assert!(
                err < 1e-4,
                "face pixel distorted by {err:.6} (expected rigid head)"
            );
        }
    }

    #[test]
    fn proportion_mismatch_while_facing_forward_causes_zero_face_distortion() {
        let rest = PersonPose::default_a_pose_local();
        // 実写の 7.5 頭身プロポーション（正面直立・鼻や肩の縦位置がアニメ立ち絵と大きく異なる）
        let mut human_live = rest;
        human_live.keypoints[kp::NOSE] = Keypoint2D::new(0.50, 0.08, 0.95);
        human_live.keypoints[kp::LEFT_EYE] = Keypoint2D::new(0.54, 0.06, 0.95);
        human_live.keypoints[kp::RIGHT_EYE] = Keypoint2D::new(0.46, 0.06, 0.95);
        human_live.keypoints[kp::LEFT_SHOULDER] = Keypoint2D::new(0.68, 0.18, 0.95);
        human_live.keypoints[kp::RIGHT_SHOULDER] = Keypoint2D::new(0.32, 0.18, 0.95);

        let rig = PoseRig2D::from_poses(&rest, &human_live, 0.55, 0);
        for (u, v) in [(0.50, 0.14), (0.44, 0.20), (0.56, 0.20), (0.50, 0.28)] {
            let (su, sv) = rig.inverse_skin(u, v);
            assert!(
                (su - u).abs() < 1e-4 && (sv - v).abs() < 1e-4,
                "facing forward should not warp face at ({u},{v}), got ({su},{sv})"
            );
        }
    }

    #[test]
    fn raising_left_arm_maps_raised_cells_back_to_rest_arm_without_warping_face() {
        let rest = PersonPose::default_a_pose_local();
        let mut live = rest;
        // 左腕（画面右側）を肩の真横〜斜め上へ挙げる
        let ls = rest.keypoints[kp::LEFT_SHOULDER];
        live.keypoints[kp::LEFT_ELBOW] = Keypoint2D::new(ls.x + 0.14, ls.y - 0.08, 0.95);
        live.keypoints[kp::LEFT_WRIST] = Keypoint2D::new(ls.x + 0.24, ls.y - 0.18, 0.95);

        let rig = PoseRig2D::from_poses(&rest, &live, 0.60, 0);

        // 挙げた左前腕の中点付近を逆変換すると、基準ポーズの左前腕（画面右・下側）へ戻る
        let (su, sv) = rig.inverse_skin(ls.x + 0.22, ls.y - 0.14);
        let rest_lw = rest.keypoints[kp::LEFT_WRIST];
        assert!(su > 0.65, "expected rest left arm side, got u={su}");
        assert!(
            sv > ls.y && (sv - rest_lw.y).abs() < 0.20,
            "expected rest left arm v near {}, got v={sv}",
            rest_lw.y
        );

        // 腕を大きく挙げても顔の中心は 1 ピクセルも歪まないこと
        let (fu, fv) = rig.inverse_skin(0.50, 0.20);
        assert!((fu - 0.50).abs() < 1e-4 && (fv - 0.20).abs() < 1e-4);
    }

    #[test]
    fn low_confidence_legs_stay_stable_for_upper_body_webcam_shots() {
        let rest = PersonPose::default_a_pose_local();
        let mut live = rest;
        // 下半身キーポイントがすべて画面外（信頼度 0.0）でも NaN や崩れが起きない
        for idx in [
            kp::LEFT_HIP,
            kp::RIGHT_HIP,
            kp::LEFT_KNEE,
            kp::RIGHT_KNEE,
            kp::LEFT_ANKLE,
            kp::RIGHT_ANKLE,
        ] {
            live.keypoints[idx] = Keypoint2D::new(0.0, 0.0, 0.0);
        }

        let rig = PoseRig2D::from_poses(&rest, &live, 0.55, 0);
        let (su, sv) = rig.inverse_skin(0.58, 0.78);
        assert!(su.is_finite() && sv.is_finite());
        assert!((su - 0.58).abs() < 0.02);
        assert!((sv - 0.78).abs() < 0.02);
    }
}
