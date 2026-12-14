//! 純粋 Rust による 2D 骨格リグおよび逆 Linear Blend Skinning (LBS) 変形モジュール。
//!
//! 立ち絵の基準骨格 (`rest_pose`) とカメラから得たリアルタイム骨格 (`live_pose`) の
//! 各ボーン角度差（Forward Kinematics）を算出し、各ピクセルをポーズ済み空間から
//! 基準空間へ逆写像することで、頭部・体幹・両腕・両脚をリアルタイムに同期描画する。

use std::f32::consts::{PI, TAU};

use asciikai_core::{PersonPose, kp};

/// 2D リグが扱うボーン総数（体幹・頭・左右上腕/前腕・左右大腿/下腿）。
pub const BONE_COUNT: usize = 10;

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

/// 10 ボーン構成の 2D ポーズリグ。
///
/// すべての回転・距離計算は立ち絵の縦横比 `aspect = trim_w / trim_h` を補正した
/// 等方 2D 空間 `(u * aspect, v)` で行うため、回転時にシアー歪みが生じない。
#[derive(Debug, Clone)]
pub struct PoseRig2D {
    aspect: f32,
    bones: [RigBone; BONE_COUNT],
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

        // 2. 体幹（Torso）: 肩中点・腰中点から傾きと自然な呼吸オフセットを算出
        let live_shoulder_mid = match (live_kp(kp::LEFT_SHOULDER), live_kp(kp::RIGHT_SHOULDER)) {
            (Some(l), Some(r)) => Some(mid(l, r)),
            (Some(l), None) => Some(add(l, sub(rest_shoulder_mid, rest_ls))),
            (None, Some(r)) => Some(add(r, sub(rest_shoulder_mid, rest_rs))),
            (None, None) => None,
        };
        let live_hip_mid = match (live_kp(kp::LEFT_HIP), live_kp(kp::RIGHT_HIP)) {
            (Some(l), Some(r)) => Some(mid(l, r)),
            _ => None,
        };

        let torso_angle = match (live_shoulder_mid, live_hip_mid) {
            (Some(ls_m), Some(lh_m)) => {
                angle_delta(sub(rest_shoulder_mid, rest_hip_mid), sub(ls_m, lh_m))
                    .unwrap_or(0.0)
                    .clamp(-0.48, 0.48)
            }
            (Some(_), None) => {
                // 腰が画面外（デスク上の上半身撮影）のときは左右肩ラインの傾きから体幹傾きを推定
                match (live_kp(kp::LEFT_SHOULDER), live_kp(kp::RIGHT_SHOULDER)) {
                    (Some(l), Some(r)) => angle_delta(sub(rest_ls, rest_rs), sub(l, r))
                        .unwrap_or(0.0)
                        .clamp(-0.35, 0.35),
                    _ => 0.0,
                }
            }
            _ => 0.0,
        };

        // 肩中点の横・縦スウェイを控えめに追従（過度なワープを防止）
        let raw_shift = live_shoulder_mid
            .map(|ls_m| sub(ls_m, rest_shoulder_mid))
            .unwrap_or([0.0, 0.0]);
        let breathe_y = if frame_index > 0 {
            (frame_index as f32 * 0.07).sin() * 0.004
        } else {
            0.0
        };
        let clamped_shift = [
            raw_shift[0].clamp(-0.14 * aspect, 0.14 * aspect),
            (raw_shift[1] * 0.6).clamp(-0.10, 0.10) + breathe_y,
        ];
        let posed_shoulder_mid = add(rest_shoulder_mid, clamped_shift);
        let torso_xform =
            Rigid2D::from_pivot_rotation(rest_shoulder_mid, posed_shoulder_mid, torso_angle);
        let posed_hip_mid = torso_xform.apply(rest_hip_mid);

        // 3. 頭部（Head）: 首をピボットに目・耳ラインと鼻ベクトルからロール角・微小並進を算出
        let rest_neck = lerp(rest_shoulder_mid, rest_nose, 0.28);
        let rest_head_tip = add(rest_neck, scale(sub(rest_nose, rest_neck), 1.85));

        let eye_roll = match (live_kp(kp::LEFT_EYE), live_kp(kp::RIGHT_EYE)) {
            (Some(le), Some(re)) => angle_delta(
                sub(rest_kp(kp::LEFT_EYE), rest_kp(kp::RIGHT_EYE)),
                sub(le, re),
            ),
            _ => match (live_kp(kp::LEFT_EAR), live_kp(kp::RIGHT_EAR)) {
                (Some(la), Some(ra)) => angle_delta(
                    sub(rest_kp(kp::LEFT_EAR), rest_kp(kp::RIGHT_EAR)),
                    sub(la, ra),
                ),
                _ => None,
            },
        };
        let neck_nose_roll = match (live_kp(kp::NOSE), live_shoulder_mid) {
            (Some(n), Some(sm)) => angle_delta(sub(rest_nose, rest_shoulder_mid), sub(n, sm)),
            _ => None,
        };
        let head_angle = match (eye_roll, neck_nose_roll) {
            (Some(er), Some(nr)) => (er * 0.72 + nr * 0.28).clamp(-0.78, 0.78),
            (Some(er), None) => er.clamp(-0.78, 0.78),
            (None, Some(nr)) => nr.clamp(-0.78, 0.78),
            (None, None) => torso_angle,
        };

        let base_posed_neck = torso_xform.apply(rest_neck);
        let head_nudge = if let Some(ln) = live_kp(kp::NOSE) {
            let expected_nose =
                Rigid2D::from_pivot_rotation(rest_neck, base_posed_neck, head_angle)
                    .apply(rest_nose);
            let diff = sub(ln, expected_nose);
            [
                (diff[0] * 0.45).clamp(-0.06 * aspect, 0.06 * aspect),
                (diff[1] * 0.45).clamp(-0.05, 0.05),
            ]
        } else {
            [0.0, 0.0]
        };
        let posed_neck = add(base_posed_neck, head_nudge);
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
            softness_upper: 0.050,
            softness_lower: 0.045,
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
            softness_upper: 0.050,
            softness_lower: 0.045,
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
            softness_upper: 0.060,
            softness_lower: 0.055,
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
            softness_upper: 0.060,
            softness_lower: 0.055,
        });

        let torso_bone = RigBone {
            posed_start: posed_hip_mid,
            posed_end: posed_shoulder_mid,
            xform: torso_xform,
            softness: 0.090,
            strength: 1.45,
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
            bones: [
                torso_bone, head_bone, l_upper, l_fore, r_upper, r_fore, l_thigh, l_shin, r_thigh,
                r_shin,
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
        for bone in &self.bones {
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
    /// 各ボーン線分からの距離に基づく 4 乗減衰逆距離重みで滑らかに逆 LBS 合成する。
    #[inline]
    pub fn inverse_skin(&self, u: f32, v: f32) -> (f32, f32) {
        let p = [u * self.aspect, v];
        let mut sum_x = 0.0_f32;
        let mut sum_y = 0.0_f32;
        let mut sum_w = 0.0_f32;

        for bone in &self.bones {
            let d2 = dist_sq_to_segment(p, bone.posed_start, bone.posed_end);
            let denom = d2 + bone.softness * bone.softness;
            let w = bone.strength / (denom * denom);
            let inv = bone.xform.apply_inverse(p);
            sum_x += inv[0] * w;
            sum_y += inv[1] * w;
            sum_w += w;
        }

        if sum_w <= f32::EPSILON {
            return (u, v);
        }
        let inv_w = 1.0 / sum_w;
        ((sum_x * inv_w) / self.aspect, sum_y * inv_w)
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

#[inline]
fn add(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn scale(a: [f32; 2], s: f32) -> [f32; 2] {
    [a[0] * s, a[1] * s]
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
    fn raising_left_arm_maps_raised_cells_back_to_rest_arm() {
        let rest = PersonPose::default_a_pose_local();
        let mut live = rest;
        // 左腕（画面右側）を肩の真横〜斜め上へ挙げる
        let ls = rest.keypoints[kp::LEFT_SHOULDER];
        live.keypoints[kp::LEFT_ELBOW] = Keypoint2D::new(ls.x + 0.14, ls.y - 0.08, 0.95);
        live.keypoints[kp::LEFT_WRIST] = Keypoint2D::new(ls.x + 0.24, ls.y - 0.18, 0.95);

        let rig = PoseRig2D::from_poses(&rest, &live, 0.60, 0);

        // 挙げた左前腕の中点付近を逆変換すると、基準ポーズの左前腕（画面右・下側）へ戻る
        let (su, sv) = rig.inverse_skin(ls.x + 0.18, ls.y - 0.12);
        let rest_lw = rest.keypoints[kp::LEFT_WRIST];
        assert!(su > 0.65, "expected rest left arm side, got u={su}");
        assert!(
            sv > ls.y && (sv - rest_lw.y).abs() < 0.18,
            "expected rest left arm v near {}, got v={sv}",
            rest_lw.y
        );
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
