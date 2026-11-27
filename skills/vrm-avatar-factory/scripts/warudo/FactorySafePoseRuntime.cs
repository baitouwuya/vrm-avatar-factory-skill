using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using UnityEngine;
using UniVRM10;
using Warudo.Core.Attributes;
using Warudo.Core.Graphs;
using Warudo.Plugins.Core.Assets.Character;

/// <summary>
/// Generic Pre-Spring Safe-Core & Secondary-Liveliness Runtime Node for VRM Avatar Factory.
/// 1. Protects ONLY the rigid inner torso/pelvis/hood core so arms hang and move naturally
///    with zero stiff T-pose, while hands & cuffs freely enter the outer skirt zone to
///    physically push and ripple the skirt via VRM SpringBone Hands + Forearms colliders.
/// 2. Drives organic secondary-motion accents (fairy-wing flutter, collar-bow ribbon breeze
///    & bounce, bunny-ear micro-twitch) through UniVRM 1.0's live SpringBone solver.
/// </summary>
[NodeType(Id = "f7a19e22-84c3-4e20-91b8-62c5f91c4d01", Title = "Factory Safe Pose Runtime", Category = "VRM Avatar Factory")]
public class FactorySafePoseRuntime : Node {
    [DataInput] public CharacterAsset Character;
    [DataInput] public float ArmPadding = 0.032f;
    [DataInput] public float SkirtCoreRatio = 0.55f;

    private SafePoseSolver solver;
    private float nextLogTime;

    [FlowInput]
    public Continuation Enter() {
        BindIfNeeded();
        if (solver != null) {
            solver.ResetMetrics();
            Debug.Log("FACTORY_SAFE_MARK t=" + Time.unscaledTime.ToString("F4", CultureInfo.InvariantCulture));
        }
        return null;
    }

    public override void OnLateUpdate() {
        BindIfNeeded();
        if (solver == null) return;
        float dt = Mathf.Clamp(Time.unscaledDeltaTime, 0.001f, 0.05f);
        solver.ApplyOnLateUpdate(dt);
    }

    public override void OnPostLateUpdate() {
        BindIfNeeded();
        if (solver == null) return;
        solver.EnforcePostLateUpdate();
        if (Time.unscaledTime >= nextLogTime) {
            nextLogTime = Time.unscaledTime + 1.0f;
            Debug.Log(solver.FormatTelemetry());
        }
    }

    private void BindIfNeeded() {
        if (Character == null || Character.GameObject == null) return;
        Vrm10Instance instance = Character.Vrm10Instance;
        if (instance == null) return;
        if (solver != null && solver.IsBoundTo(instance)) return;

        solver = new SafePoseSolver();
        solver.Configure(Character, instance, ArmPadding, SkirtCoreRatio);
    }

    private sealed class SafePoseSolver {
        private struct AccentJoint {
            public VRM10SpringBoneJoint Joint;
            public float BaseStiffness;
            public float BaseDrag;
            public float BaseGravityPower;
            public Vector3 BaseGravityDir;
            public int Side; // -1 left, +1 right, 0 center
            public float ChainFrac; // 0 near root -> 1 near tip
            public bool IsLateral; // true for horizontal whale/elf/floppy ears, false for upright bunny ears
        }

        private static readonly PropertyInfo BlittableProp =
            typeof(VRM10SpringBoneJoint).GetProperty("Blittable", BindingFlags.Public | BindingFlags.Instance);
        private MethodInfo setJointLevelMethod;
        private readonly object[] invokeArgs = new object[2];

        private CharacterAsset character;
        private Vrm10Instance vrmInstance;
        private Transform hips, chest, head;
        private Transform leftUpperArm, leftLowerArm, leftHand;
        private Transform rightUpperArm, rightLowerArm, rightHand;

        // Auto-blink + Safe Rear-Hemisphere Camera LookAt guard
        private SkinnedMeshRenderer faceSmr;
        private int idxEyeClose = -1;
        private readonly List<int> winkSuppressIndices = new List<int>();
        private float nextBlinkTime = -1f;
        private float blinkStartTime = -100f;
        private bool autoBlinkActive;
        private float smoothLookAtFactor = 1f;
        private float baseLookAtWeight = 1f;
        private bool lookAtGuardActive;
        private MemberInfo lookAtEnabledMember;
        private MemberInfo lookAtWeightMember;
        private MemberInfo lookAtTargetMember;
        private MethodInfo setDataInputMethod;
        private Transform leftEyeBone, rightEyeBone;
        private Quaternion leftEyeRestLocalRot = Quaternion.identity;
        private Quaternion rightEyeRestLocalRot = Quaternion.identity;
        private bool hasEyeRestRot;

        private readonly List<Transform[]> skirtChains = new List<Transform[]>();
        private readonly List<AccentJoint> wingJoints = new List<AccentJoint>();
        private readonly List<AccentJoint> bowJoints = new List<AccentJoint>();
        private readonly List<AccentJoint> earJoints = new List<AccentJoint>();

        private float armPadding = 0.032f;
        private float skirtCoreRatio = 0.55f;

        // Multi-tier skirt radii (hips-local):
        // - tierY/tierR store live maxR for telemetry & outer-skirt touch detection.
        // - smoothConeY/smoothConeR store a heavily low-pass filtered mean radial profile
        //   across all skirt chains + balanced fabricPad so distal hand/forearm clearance
        //   glides cleanly outside the ruffles with ZERO SpringBone->arm feedback jitter!
        private readonly float[] tierY = new float[4];
        private readonly float[] tierR = new float[4];
        private readonly float[] smoothConeY = new float[4];
        private readonly float[] smoothConeR = new float[4];
        private bool smoothConeInitialized;
        private int tierCount = 2;
        private float skirtTopY = 0.08f;
        private float skirtBottomY = -0.22f;
        private float smoothSkirtTopY = 0.08f;
        private float smoothSkirtBottomY = -0.22f;
        private float smoothFlareL;
        private float smoothFlareR;

        // Static, scale-adaptive anatomical body-core dimensions measured ONCE at bind
        // (C1-continuous profile with ZERO step-function cliff at waist/skirtTopY!)
        private float shoulderHalfW = 0.11f;
        private float torsoHeight = 0.32f;
        private float coreChestR = 0.090f;
        private float coreWaistR = 0.094f;
        private float corePelvisR = 0.118f;
        private float coreTopY = 0.30f;
        private float coreWaistY = 0.06f;
        private float corePelvisY = -0.06f;
        private float coreBottomY = -0.22f;

        // Temporal smoothing state (parent-local rotation deltas on UpperArm only — NEVER snaps elbows!)
        private Quaternion smoothDeltaL = Quaternion.identity;
        private Quaternion smoothDeltaR = Quaternion.identity;
        private Quaternion lastWrittenLocalL = Quaternion.identity;
        private Quaternion lastWrittenLocalR = Quaternion.identity;
        private bool hasWrittenL;
        private bool hasWrittenR;

        // Inner hood/head dome ellipsoid in head-local space
        private Vector3 headDomeCenter = new Vector3(0f, 0.09f, 0f);
        private Vector3 headDomeRadii = new Vector3(0.135f, 0.155f, 0.135f);

        // Motion energy + organic secondary-accent clocks
        private Vector3 lastRootPos;
        private Quaternion lastChestRot = Quaternion.identity;
        private bool hasLastKinematics;
        private float smoothMotionEnergy;
        private float nextEarTwitchTime = -1f;
        private float earTwitchStart = -100f;
        private int earTwitchSide = -1;
        private float nextWingBurstTime = -1f;
        private float wingBurstStart = -100f;

        // Telemetry
        private float rawMinCoreClr = float.PositiveInfinity;
        private float postMinCoreClr = float.PositiveInfinity;
        private float rawMinSkirtClr = float.PositiveInfinity;
        private float postMinSkirtClr = float.PositiveInfinity;
        private float postMinHeadClr = float.PositiveInfinity;
        private float maxArmCorrectionDeg;
        private float maxFrameStepDeg;
        private int coreClipFrames;
        private int skirtClipFrames;
        private int headClipFrames;
        private int handSkirtTouchFrames;
        private int framesProcessed;

        public bool IsBoundTo(Vrm10Instance inst) {
            return vrmInstance != null && ReferenceEquals(vrmInstance, inst);
        }

        public void ResetMetrics() {
            rawMinCoreClr = float.PositiveInfinity;
            postMinCoreClr = float.PositiveInfinity;
            rawMinSkirtClr = float.PositiveInfinity;
            postMinSkirtClr = float.PositiveInfinity;
            postMinHeadClr = float.PositiveInfinity;
            maxArmCorrectionDeg = 0f;
            maxFrameStepDeg = 0f;
            coreClipFrames = 0;
            skirtClipFrames = 0;
            headClipFrames = 0;
            handSkirtTouchFrames = 0;
            framesProcessed = 0;
            smoothDeltaL = Quaternion.identity;
            smoothDeltaR = Quaternion.identity;
            smoothFlareL = 0f;
            smoothFlareR = 0f;
            smoothConeInitialized = false;
            hasWrittenL = false;
            hasWrittenR = false;
            float now = Time.unscaledTime;
            nextEarTwitchTime = now + 2.2f;
            nextWingBurstTime = now + 1.4f;
            earTwitchStart = -100f;
            wingBurstStart = -100f;
            nextBlinkTime = now + 2.1f;
            blinkStartTime = -100f;
            autoBlinkActive = false;
            smoothLookAtFactor = 1f;
            if (faceSmr != null && idxEyeClose >= 0) {
                faceSmr.SetBlendShapeWeight(idxEyeClose, 0f);
            }
        }

        public string FormatTelemetry() {
            float rs = float.IsInfinity(rawMinCoreClr) ? 1f : rawMinCoreClr;
            float ps = float.IsInfinity(postMinCoreClr) ? 1f : postMinCoreClr;
            float rsk = float.IsInfinity(rawMinSkirtClr) ? 1f : rawMinSkirtClr;
            float psk = float.IsInfinity(postMinSkirtClr) ? 1f : postMinSkirtClr;
            float ph = float.IsInfinity(postMinHeadClr) ? 1f : postMinHeadClr;
            return "FACTORY_SAFE_STATS frames=" + framesProcessed +
                   " skirtChains=" + skirtChains.Count +
                   " handSkirtTouch=" + handSkirtTouchFrames +
                   " rawMinSkirtClr=" + rsk.ToString("F4", CultureInfo.InvariantCulture) +
                   " minSkirtClr=" + psk.ToString("F4", CultureInfo.InvariantCulture) +
                   " skirtClipFrames=" + skirtClipFrames +
                   " rawMinCoreClr=" + rs.ToString("F4", CultureInfo.InvariantCulture) +
                   " minCoreClr=" + ps.ToString("F4", CultureInfo.InvariantCulture) +
                   " minHeadClr=" + ph.ToString("F4", CultureInfo.InvariantCulture) +
                   " maxCorrDeg=" + maxArmCorrectionDeg.ToString("F1", CultureInfo.InvariantCulture) +
                   " maxStepDeg=" + maxFrameStepDeg.ToString("F1", CultureInfo.InvariantCulture) +
                   " coneR=(" + smoothConeR[0].ToString("F3", CultureInfo.InvariantCulture) + ".." +
                   smoothConeR[Mathf.Max(0, tierCount - 1)].ToString("F3", CultureInfo.InvariantCulture) + ")";
        }

        private static Transform GetVrmBone(Vrm10Instance instance, CharacterAsset asset, HumanBodyBones bone) {
            Transform t;
            if (instance != null && instance.TryGetBoneTransform(bone, out t) && t != null) return t;
            return asset != null && asset.Animator != null ? asset.Animator.GetBoneTransform(bone) : null;
        }

        private static int DetectSide(string name, Transform tr, Transform refCenter) {
            if (!string.IsNullOrEmpty(name)) {
                if (name.IndexOf("_L", StringComparison.OrdinalIgnoreCase) >= 0) return -1;
                if (name.IndexOf("_R", StringComparison.OrdinalIgnoreCase) >= 0) return 1;
            }
            if (tr != null && refCenter != null) {
                float dx = Vector3.Dot(tr.position - refCenter.position, refCenter.right);
                if (Mathf.Abs(dx) > 0.01f) return dx < 0f ? -1 : 1;
            }
            return 0;
        }

        public void Configure(CharacterAsset ch, Vrm10Instance inst, float pad, float coreRatio) {
            character = ch;
            vrmInstance = inst;
            setJointLevelMethod = null;
            armPadding = Mathf.Clamp(pad, 0.025f, 0.095f);
            skirtCoreRatio = Mathf.Clamp(coreRatio, 0.45f, 0.78f);

            hips = GetVrmBone(inst, ch, HumanBodyBones.Hips);
            chest = GetVrmBone(inst, ch, HumanBodyBones.UpperChest)
                    ?? GetVrmBone(inst, ch, HumanBodyBones.Chest)
                    ?? hips;
            head = GetVrmBone(inst, ch, HumanBodyBones.Head);
            leftUpperArm = GetVrmBone(inst, ch, HumanBodyBones.LeftUpperArm);
            leftLowerArm = GetVrmBone(inst, ch, HumanBodyBones.LeftLowerArm);
            leftHand = GetVrmBone(inst, ch, HumanBodyBones.LeftHand);
            rightUpperArm = GetVrmBone(inst, ch, HumanBodyBones.RightUpperArm);
            rightLowerArm = GetVrmBone(inst, ch, HumanBodyBones.RightLowerArm);
            rightHand = GetVrmBone(inst, ch, HumanBodyBones.RightHand);

            skirtChains.Clear();
            wingJoints.Clear();
            bowJoints.Clear();
            earJoints.Clear();

            if (inst.SpringBone != null && inst.SpringBone.Springs != null) {
                foreach (var sp in inst.SpringBone.Springs) {
                    if (sp == null || sp.Joints == null || sp.Joints.Count == 0) continue;
                    string sname = sp.Name ?? "";
                    if (sname.IndexOf("Skirt", StringComparison.OrdinalIgnoreCase) >= 0 && sp.Joints.Count >= 2) {
                        var chain = sp.Joints.Where(j => j != null).Select(j => j.transform).ToArray();
                        if (chain.Length >= 2) skirtChains.Add(chain);
                    } else if (sname.IndexOf("Wing", StringComparison.OrdinalIgnoreCase) >= 0) {
                        int count = sp.Joints.Count;
                        for (int idx = 0; idx < count; idx++) {
                            var j = sp.Joints[idx];
                            if (j == null) continue;
                            wingJoints.Add(new AccentJoint {
                                Joint = j,
                                BaseStiffness = j.m_stiffnessForce,
                                BaseDrag = j.m_dragForce,
                                BaseGravityPower = j.m_gravityPower,
                                BaseGravityDir = j.m_gravityDir,
                                Side = DetectSide(sname, j.transform, chest ?? hips),
                                ChainFrac = count > 1 ? (float)idx / (count - 1) : 1f
                            });
                        }
                    } else if (sname.IndexOf("Bow", StringComparison.OrdinalIgnoreCase) >= 0 ||
                               sname.IndexOf("Ribbon", StringComparison.OrdinalIgnoreCase) >= 0) {
                        int count = sp.Joints.Count;
                        for (int idx = 0; idx < count; idx++) {
                            var j = sp.Joints[idx];
                            if (j == null) continue;
                            bowJoints.Add(new AccentJoint {
                                Joint = j,
                                BaseStiffness = j.m_stiffnessForce,
                                BaseDrag = j.m_dragForce,
                                BaseGravityPower = j.m_gravityPower,
                                BaseGravityDir = j.m_gravityDir,
                                Side = DetectSide(sname, j.transform, chest ?? hips),
                                ChainFrac = count > 1 ? (float)idx / (count - 1) : 1f
                            });
                        }
                    } else if (sname.IndexOf("Ear", StringComparison.OrdinalIgnoreCase) >= 0) {
                        int count = sp.Joints.Count;
                        bool isLateral = false;
                        if (count >= 2 && sp.Joints[0] != null && sp.Joints[count - 1] != null && head != null) {
                            Vector3 span = sp.Joints[count - 1].transform.position - sp.Joints[0].transform.position;
                            isLateral = Mathf.Abs(Vector3.Dot(span, head.right)) > Mathf.Abs(Vector3.Dot(span, head.up));
                        }
                        for (int idx = 0; idx < count; idx++) {
                            var j = sp.Joints[idx];
                            if (j == null) continue;
                            earJoints.Add(new AccentJoint {
                                Joint = j,
                                BaseStiffness = j.m_stiffnessForce,
                                BaseDrag = j.m_dragForce,
                                BaseGravityPower = j.m_gravityPower,
                                BaseGravityDir = j.m_gravityDir,
                                Side = DetectSide(sname, j.transform, head ?? chest),
                                ChainFrac = count > 1 ? (float)idx / (count - 1) : 1f,
                                IsLateral = isLateral
                            });
                        }
                    }
                }
            }

            MeasureAnatomicalCoreBounds();
            MeasureHeadHoodBounds(inst);
            ConfigureBlinkAndLookAt(ch, inst);
            ResetMetrics();
            Debug.Log("FACTORY_SAFE_BIND inst=" + inst.name +
                      " hips=" + (hips != null ? hips.name : "NULL") +
                      " springs=" + (inst.SpringBone != null ? inst.SpringBone.Springs.Count : 0) +
                      " groups=" + (inst.SpringBone != null ? inst.SpringBone.ColliderGroups.Count : 0) +
                      " skirtChains=" + skirtChains.Count +
                      " wingJoints=" + wingJoints.Count +
                      " bowJoints=" + bowJoints.Count +
                      " earJoints=" + earJoints.Count +
                      " shHalfW=" + shoulderHalfW.ToString("F3", CultureInfo.InvariantCulture) +
                      " coreR=(" + coreChestR.ToString("F3", CultureInfo.InvariantCulture) + "," +
                      coreWaistR.ToString("F3", CultureInfo.InvariantCulture) + "," +
                      corePelvisR.ToString("F3", CultureInfo.InvariantCulture) + ")" +
                      " headRadii=(" + headDomeRadii.x.ToString("F3", CultureInfo.InvariantCulture) + "," +
                      headDomeRadii.y.ToString("F3", CultureInfo.InvariantCulture) + "," +
                      headDomeRadii.z.ToString("F3", CultureInfo.InvariantCulture) + ")");
        }

        private void MeasureAnatomicalCoreBounds() {
            if (hips == null) return;
            Vector3 axis = SafeDir(hips.up, Vector3.up);
            if (leftUpperArm != null && rightUpperArm != null) {
                Vector3 lRel = leftUpperArm.position - hips.position;
                Vector3 rRel = rightUpperArm.position - hips.position;
                shoulderHalfW = Mathf.Clamp(0.5f * Horizontal(leftUpperArm.position - rightUpperArm.position, axis).magnitude, 0.075f, 0.165f);
                torsoHeight = Mathf.Clamp(0.5f * (Vector3.Dot(lRel, axis) + Vector3.Dot(rRel, axis)), 0.22f, 0.45f);
            } else {
                shoulderHalfW = 0.105f;
                torsoHeight = 0.30f;
            }
            // Scale-adaptive rigid inner body core ONLY (ribcage + waist + pelvis/inner-thighs).
            // Deliberately stays inside the natural arm hang line so chibi AND tall avatars alike
            // swing arms smoothly across the outer skirt bell with zero cliff or stiff A-pose.
            float ratioGain = Mathf.Clamp(skirtCoreRatio / 0.55f, 0.85f, 1.15f);
            coreChestR = Mathf.Clamp(shoulderHalfW * 0.76f, 0.068f, 0.115f);
            coreWaistR = Mathf.Clamp(shoulderHalfW * 0.80f, 0.072f, 0.120f);
            corePelvisR = Mathf.Clamp(shoulderHalfW * 1.02f * ratioGain, 0.088f, 0.145f);
            coreTopY = torsoHeight * 0.92f;
            coreWaistY = torsoHeight * 0.20f;
            corePelvisY = -torsoHeight * 0.22f;
            coreBottomY = -torsoHeight * 0.72f;
        }

        private static MemberInfo FindMember(Type t, string name) {
            const BindingFlags flags = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;
            FieldInfo fi = t.GetField(name, flags);
            if (fi != null) return fi;
            return t.GetProperty(name, flags);
        }

        private static object ReadMember(MemberInfo m, object target) {
            if (m == null || target == null) return null;
            var fi = m as FieldInfo;
            if (fi != null) return fi.GetValue(target);
            var pi = m as PropertyInfo;
            if (pi != null) return pi.GetValue(target, null);
            return null;
        }

        private static bool TryGetDefaultLocalRotation(Vrm10Instance inst, Transform bone, out Quaternion rot) {
            rot = bone != null ? bone.localRotation : Quaternion.identity;
            if (inst == null || bone == null) return false;
            try {
                PropertyInfo dtsProp = inst.GetType().GetProperty("DefaultTransformStates", BindingFlags.Public | BindingFlags.Instance);
                object dts = dtsProp != null ? dtsProp.GetValue(inst, null) : null;
                if (dts != null) {
                    MethodInfo tryGet = dts.GetType().GetMethod("TryGetValue");
                    if (tryGet != null) {
                        object[] args = new object[] { bone, null };
                        if (Convert.ToBoolean(tryGet.Invoke(dts, args)) && args[1] != null) {
                            object st = args[1];
                            MemberInfo lr = FindMember(st.GetType(), "LocalRotation");
                            object val = ReadMember(lr, st);
                            if (val is Quaternion) {
                                rot = (Quaternion)val;
                                return true;
                            }
                        }
                    }
                }
            } catch { }
            return false;
        }

        private void ConfigureBlinkAndLookAt(CharacterAsset ch, Vrm10Instance inst) {
            faceSmr = null;
            idxEyeClose = -1;
            winkSuppressIndices.Clear();
            leftEyeBone = GetVrmBone(inst, ch, HumanBodyBones.LeftEye);
            rightEyeBone = GetVrmBone(inst, ch, HumanBodyBones.RightEye);
            bool gotL = TryGetDefaultLocalRotation(inst, leftEyeBone, out leftEyeRestLocalRot);
            bool gotR = TryGetDefaultLocalRotation(inst, rightEyeBone, out rightEyeRestLocalRot);
            hasEyeRestRot = (leftEyeBone != null || rightEyeBone != null) && (gotL || gotR || true);
            foreach (var smr in inst.GetComponentsInChildren<SkinnedMeshRenderer>(true)) {
                if (smr == null || smr.sharedMesh == null || smr.sharedMesh.blendShapeCount <= 0) continue;
                int closeIdx = smr.sharedMesh.GetBlendShapeIndex("Fcl_EYE_Close");
                if (closeIdx >= 0) {
                    faceSmr = smr;
                    idxEyeClose = closeIdx;
                    string[] suppressNames = new[] {
                        "Fcl_EYE_Joy_L", "Fcl_EYE_Joy_R", "Fcl_EYE_Joy",
                        "Fcl_EYE_Close_L", "Fcl_EYE_Close_R", "Fcl_ALL_Joy"
                    };
                    foreach (string bn in suppressNames) {
                        int bi = smr.sharedMesh.GetBlendShapeIndex(bn);
                        if (bi >= 0) winkSuppressIndices.Add(bi);
                    }
                    break;
                }
            }

            lookAtGuardActive = false;
            if (ch != null) {
                Type ct = ch.GetType();
                lookAtEnabledMember = FindMember(ct, "LookAtEnabled");
                lookAtWeightMember = FindMember(ct, "LookAtWeight");
                lookAtTargetMember = FindMember(ct, "LookAtTarget");
                setDataInputMethod = ct.GetMethod("SetDataInput", new[] { typeof(string), typeof(object), typeof(bool) });
                if (lookAtEnabledMember != null && lookAtWeightMember != null) {
                    try {
                        bool en = Convert.ToBoolean(ReadMember(lookAtEnabledMember, ch));
                        float w = Convert.ToSingle(ReadMember(lookAtWeightMember, ch));
                        if (en && w > 0.01f) {
                            baseLookAtWeight = Mathf.Clamp01(w);
                            lookAtGuardActive = true;
                        }
                    } catch { }
                }
            }
            Debug.Log("FACTORY_EXPR_LOOKAT_INIT face=" + (faceSmr != null ? faceSmr.name : "NULL") +
                      " idxClose=" + idxEyeClose + " lookAtGuard=" + lookAtGuardActive +
                      " baseLookW=" + baseLookAtWeight.ToString("F2", CultureInfo.InvariantCulture) +
                      " eyeRestFromVrm=(" + gotL + "," + gotR + ")" +
                      " eyes=(" + (leftEyeBone != null ? leftEyeBone.name : "NULL") + "," +
                      (rightEyeBone != null ? rightEyeBone.name : "NULL") + ")");
        }

        private void UpdateSafeLookAtWeight(float dt) {
            if (!lookAtGuardActive || character == null || character.GameObject == null || lookAtTargetMember == null) return;
            try {
                object tgtObj = ReadMember(lookAtTargetMember, character);
                if (tgtObj == null) return;
                MemberInfo goMember = FindMember(tgtObj.GetType(), "GameObject");
                GameObject tgtGo = ReadMember(goMember, tgtObj) as GameObject;
                if (tgtGo == null) return;

                Transform rootTr = character.GameObject.transform;
                Vector3 up = Vector3.up;
                Vector3 fwd = SafeDir(Horizontal(rootTr.forward, up), Vector3.forward);
                Vector3 toCam = SafeDir(Horizontal(tgtGo.transform.position - rootTr.position, up), fwd);
                float dot = Vector3.Dot(fwd, toCam);
                // Keep full camera LookAt across the front & 3/4 hemisphere (+/-75 deg),
                // and smoothly fade to 0.0 before turning away during 360° back view so the neck never twists backward!
                float desiredFactor = SmoothStep01((dot - (-0.06f)) / 0.36f);
                float alpha = 1f - Mathf.Exp(-9.0f * dt);
                smoothLookAtFactor = Mathf.Lerp(smoothLookAtFactor, desiredFactor, alpha);
                float newWeight = baseLookAtWeight * smoothLookAtFactor;

                if (setDataInputMethod != null) {
                    setDataInputMethod.Invoke(character, new object[] { "LookAtWeight", newWeight, false });
                } else {
                    var fi = lookAtWeightMember as FieldInfo;
                    if (fi != null) fi.SetValue(character, newWeight);
                    else {
                        var pi = lookAtWeightMember as PropertyInfo;
                        if (pi != null && pi.CanWrite) pi.SetValue(character, newWeight, null);
                    }
                }
            } catch { }
        }

        private void ClampEyeBonesSafe(float maxEyeAngleDeg) {
            if (!hasEyeRestRot) return;
            // Scale clamp further down during rear-hemisphere turns so eyes return smoothly to neutral!
            float lim = Mathf.Max(0.5f, maxEyeAngleDeg * Mathf.Clamp01(smoothLookAtFactor));
            if (leftEyeBone != null) {
                leftEyeBone.localRotation = Quaternion.RotateTowards(leftEyeRestLocalRot, leftEyeBone.localRotation, lim);
            }
            if (rightEyeBone != null) {
                rightEyeBone.localRotation = Quaternion.RotateTowards(rightEyeRestLocalRot, rightEyeBone.localRotation, lim);
            }
        }

        private void ApplyNaturalAutoBlink() {
            if (faceSmr == null || idxEyeClose < 0) return;
            float now = Time.unscaledTime;
            if (nextBlinkTime < 0f) nextBlinkTime = now + 2.1f;

            // Suppress blinking whenever a wink or closed-eye expression is active!
            bool suppressed = false;
            foreach (int bi in winkSuppressIndices) {
                if (faceSmr.GetBlendShapeWeight(bi) > 12f) {
                    suppressed = true;
                    break;
                }
            }
            if (suppressed) {
                if (autoBlinkActive) {
                    faceSmr.SetBlendShapeWeight(idxEyeClose, 0f);
                    autoBlinkActive = false;
                }
                blinkStartTime = -100f;
                return;
            }
            if (now >= nextBlinkTime) {
                blinkStartTime = now;
                float phase = Mathf.Abs(Mathf.Sin(now * 1.73f));
                nextBlinkTime = now + 3.4f + 0.8f * phase;
            }
            float u = (now - blinkStartTime) / 0.14f;
            if (u >= 0f && u <= 1f) {
                float blink01 = Mathf.Sin(Mathf.PI * u);
                float blinkWeight = blink01 * blink01 * 96f;
                faceSmr.SetBlendShapeWeight(idxEyeClose, blinkWeight);
                autoBlinkActive = true;
            } else if (autoBlinkActive) {
                // ALWAYS explicitly reopen eyes cleanly to 0% after the blink finishes!
                faceSmr.SetBlendShapeWeight(idxEyeClose, 0f);
                autoBlinkActive = false;
            }
        }

        private void MeasureHeadHoodBounds(Vrm10Instance inst) {
            if (head == null) return;
            SkinnedMeshRenderer hood = inst.GetComponentsInChildren<SkinnedMeshRenderer>(true)
                .FirstOrDefault(s => s != null && s.name.IndexOf("hood", StringComparison.OrdinalIgnoreCase) >= 0);
            if (hood == null) return;
            if (hood.sharedMesh != null && hood.sharedMesh.isReadable) {
                Vector3[] verts = hood.sharedMesh.vertices;
                Transform root = hood.rootBone != null ? hood.rootBone : inst.transform;
                Quaternion invH = Quaternion.Inverse(head.rotation);
                Vector3 hp = head.position;
                Vector3 dMin = new Vector3(float.PositiveInfinity, float.PositiveInfinity, float.PositiveInfinity);
                Vector3 dMax = new Vector3(float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity);
                int cnt = 0;
                int step = Mathf.Max(1, verts.Length / 2000);
                for (int i = 0; i < verts.Length; i += step) {
                    Vector3 lp = invH * (root.TransformPoint(verts[i]) - hp);
                    if (lp.y <= 0.25f) {
                        dMin = Vector3.Min(dMin, lp);
                        dMax = Vector3.Max(dMax, lp);
                        cnt++;
                    }
                }
                if (cnt >= 40) {
                    Vector3 c = (dMin + dMax) * 0.5f;
                    Vector3 e = (dMax - dMin) * 0.5f;
                    // Use 0.85x inner dome so hands can wave expressively near hood without rigid repulsion
                    headDomeCenter = new Vector3(0f, c.y, c.z);
                    headDomeRadii = new Vector3(
                        Mathf.Clamp(Mathf.Max(Mathf.Abs(dMin.x), Mathf.Abs(dMax.x)) * 0.85f, 0.11f, 0.18f),
                        Mathf.Clamp(e.y * 0.85f, 0.12f, 0.18f),
                        Mathf.Clamp(e.z * 0.85f, 0.11f, 0.17f));
                    return;
                }
            }
            Bounds b = hood.bounds;
            Vector3 cLocal = head.InverseTransformPoint(b.center);
            headDomeCenter = new Vector3(cLocal.x, Mathf.Clamp(cLocal.y * 0.45f, 0.04f, 0.12f), cLocal.z);
            headDomeRadii = new Vector3(
                Mathf.Clamp(b.extents.x * 0.82f, 0.11f, 0.17f),
                Mathf.Clamp(b.extents.x * 0.92f, 0.12f, 0.18f),
                Mathf.Clamp(b.extents.z * 0.82f, 0.11f, 0.17f));
        }

        private bool EnsureSpringRuntime(out object springRuntime) {
            springRuntime = null;
            if (vrmInstance == null || vrmInstance.Runtime == null || vrmInstance.Runtime.SpringBone == null) return false;
            springRuntime = vrmInstance.Runtime.SpringBone;
            if (setJointLevelMethod == null) {
                setJointLevelMethod = springRuntime.GetType().GetMethod("SetJointLevel", BindingFlags.Public | BindingFlags.Instance);
            }
            return setJointLevelMethod != null && BlittableProp != null;
        }

        private void PushJointForce(object springRuntime, AccentJoint aj, Vector3 worldForce) {
            if (aj.Joint == null) return;
            float mag = worldForce.magnitude;
            aj.Joint.m_stiffnessForce = aj.BaseStiffness;
            aj.Joint.m_dragForce = aj.BaseDrag;
            aj.Joint.m_gravityPower = mag;
            aj.Joint.m_gravityDir = mag > 0.0001f ? worldForce / mag : Vector3.down;
            invokeArgs[0] = aj.Joint.transform;
            invokeArgs[1] = BlittableProp.GetValue(aj.Joint, null);
            setJointLevelMethod.Invoke(springRuntime, invokeArgs);
        }

        private void UpdateSecondaryLiveliness(float dt) {
            object springRuntime;
            if (!EnsureSpringRuntime(out springRuntime)) return;
            if (wingJoints.Count == 0 && bowJoints.Count == 0 && earJoints.Count == 0) return;

            Transform rootTr = character.GameObject.transform;
            Vector3 rootPos = rootTr.position;
            Quaternion chestRot = chest != null ? chest.rotation : rootTr.rotation;
            float rawMotion = 0f;
            if (hasLastKinematics && dt > 0.0001f) {
                float linSpeed = (rootPos - lastRootPos).magnitude / dt;
                float angSpeed = Quaternion.Angle(lastChestRot, chestRot) / dt;
                rawMotion = Mathf.Clamp01(linSpeed * 0.55f + angSpeed * 0.014f);
            }
            lastRootPos = rootPos;
            lastChestRot = chestRot;
            hasLastKinematics = true;
            smoothMotionEnergy = Mathf.Lerp(smoothMotionEnergy, rawMotion, 1f - Mathf.Exp(-6f * dt));

            float now = Time.unscaledTime;
            if (nextWingBurstTime < 0f) nextWingBurstTime = now + 1.4f;
            if (nextEarTwitchTime < 0f) nextEarTwitchTime = now + 2.2f;

            // 1. Fairy Wings: graceful backward/outward fairy-wing flutter (NEVER folds forward into torso/head!)
            if (wingJoints.Count > 0) {
                if (now >= nextWingBurstTime) {
                    wingBurstStart = now;
                    nextWingBurstTime = now + 4.8f;
                }
                float burstU = (now - wingBurstStart) / 0.95f;
                float burstWave = 0f;
                if (burstU >= 0f && burstU <= 1f) {
                    float env = Mathf.Sin(Mathf.PI * burstU);
                    burstWave = env * env * Mathf.Sin(3f * Mathf.PI * burstU);
                }
                // Oscillate strictly in the rear hemisphere: -0.05 (open) to -0.65 (swept gracefully back)
                float breath01 = 0.5f + 0.5f * Mathf.Sin(now * 2.8f);
                float motionBoost = 1.0f + smoothMotionEnergy * 0.65f;
                float rearSweep = (0.14f + 0.34f * breath01 + Mathf.Abs(burstWave) * 0.42f) * motionBoost;
                float upLift = (0.08f + 0.16f * Mathf.Sin(now * 2.8f + 0.5f) + burstWave * 0.20f);

                Transform wb = chest != null ? chest : rootTr;
                Vector3 wUp = SafeDir(wb.up, Vector3.up);
                Vector3 wFwd = SafeDir(Horizontal(wb.forward, wUp), rootTr.forward);
                Vector3 wRight = SafeDir(Vector3.Cross(wUp, wFwd), rootTr.right);

                foreach (AccentJoint aj in wingJoints) {
                    float tipGain = Mathf.Lerp(0.70f, 1.15f, aj.ChainFrac);
                    Vector3 baseGrav = aj.BaseGravityDir * aj.BaseGravityPower;
                    Vector3 force = baseGrav
                        - wFwd * (rearSweep * tipGain)
                        + wUp * (upLift * tipGain)
                        + wRight * (aj.Side * (0.12f * (1f - breath01) * tipGain));
                    PushJointForce(springRuntime, aj, force);
                }
            }

            // 2. Front Collar Bow & Hanging Ribbons: delicate silk breeze & subtle motion bounce
            if (bowJoints.Count > 0) {
                Transform bb = chest != null ? chest : rootTr;
                Vector3 bUp = SafeDir(bb.up, Vector3.up);
                Vector3 bFwd = SafeDir(Horizontal(bb.forward, bUp), rootTr.forward);
                Vector3 bRight = SafeDir(Vector3.Cross(bUp, bFwd), rootTr.right);

                float dyn = 1.0f + smoothMotionEnergy * 0.80f;
                foreach (AccentJoint aj in bowJoints) {
                    float sidePhase = aj.Side < 0 ? 0f : 0.70f;
                    float sway = Mathf.Sin(now * 2.6f + sidePhase) * 0.13f * dyn;
                    float lift = (0.05f + 0.05f * Mathf.Sin(now * 2.1f) + smoothMotionEnergy * 0.10f);
                    float tipGain = Mathf.Lerp(0.45f, 1.05f, aj.ChainFrac);
                    Vector3 baseGrav = aj.BaseGravityDir * aj.BaseGravityPower;
                    Vector3 force = baseGrav
                        + bFwd * (lift * tipGain)
                        + bRight * (sway * tipGain);
                    PushJointForce(springRuntime, aj, force);
                }
            }

            // 3. Bunny Ears: gentle ambient liveliness + playful periodic asymmetric ear micro-twitch!
            if (earJoints.Count > 0) {
                if (now >= nextEarTwitchTime) {
                    earTwitchStart = now;
                    earTwitchSide = -earTwitchSide;
                    nextEarTwitchTime = now + 5.2f;
                }
                float earU = (now - earTwitchStart) / 0.44f;
                float flick = 0f;
                if (earU >= 0f && earU <= 1f) {
                    float env = Mathf.Sin(Mathf.PI * earU);
                    flick = env * env * Mathf.Sin(2f * Mathf.PI * earU);
                }
                Transform eb = head != null ? head : rootTr;
                Vector3 eUp = SafeDir(eb.up, Vector3.up);
                Vector3 eFwd = SafeDir(Horizontal(eb.forward, eUp), rootTr.forward);
                Vector3 eRight = SafeDir(Vector3.Cross(eUp, eFwd), rootTr.right);
                float softSway = Mathf.Sin(now * 2.1f) * 0.08f;

                float dyn = 1.0f + smoothMotionEnergy * 0.60f;
                foreach (AccentJoint aj in earJoints) {
                    float asym = aj.Side == earTwitchSide ? 1.0f : 0.30f;
                    Vector3 baseGrav = aj.BaseGravityDir * aj.BaseGravityPower;
                    Vector3 pulse;
                    if (aj.IsLateral) {
                        // Cartilage-supported lateral ears: hold a proud, slightly perked-up posture
                        // and pivot crisply from the base (stronger at root -> lighter at tip so the ear NEVER curls like rubber!)
                        float baseGain = Mathf.Lerp(1.05f, 0.45f, aj.ChainFrac);
                        float perkBias = 0.10f * baseGain; // gentle constant cartilage lift
                        float twitch = (0.24f * flick * asym + 0.045f * Mathf.Sin(now * 2.2f + (aj.Side < 0 ? 0f : 0.4f))) * dyn * baseGain;
                        pulse = eUp * (perkBias + twitch) + eFwd * (0.08f * flick * asym * baseGain);
                    } else {
                        pulse = (eRight * (aj.Side * (0.34f * flick * asym + softSway)) +
                                 eFwd * (0.18f * flick * asym));
                    }
                    PushJointForce(springRuntime, aj, baseGrav + pulse);
                }
            }
        }

        private static Vector3 Horizontal(Vector3 v, Vector3 axis) {
            return v - axis * Vector3.Dot(v, axis);
        }

        private static Vector3 SafeDir(Vector3 v, Vector3 fallback) {
            return v.sqrMagnitude > 1e-6f ? v.normalized : fallback.normalized;
        }

        private static void RotateBoneTowardPoint(Transform bone, Vector3 curPt, Vector3 targetPt) {
            if (bone == null) return;
            Vector3 cur = curPt - bone.position;
            Vector3 des = targetPt - bone.position;
            if (cur.sqrMagnitude < 1e-6f || des.sqrMagnitude < 1e-6f) return;
            bone.rotation = Quaternion.FromToRotation(cur, des) * bone.rotation;
        }

        private void UpdateLiveSkirtCone(Vector3 axis, float dt) {
            if (hips == null || skirtChains.Count == 0) {
                tierCount = 2;
                tierY[0] = 0.08f; tierR[0] = 0.14f;
                tierY[1] = -0.22f; tierR[1] = 0.28f;
                skirtTopY = tierY[0] + 0.03f;
                skirtBottomY = tierY[1] - 0.04f;
                if (!smoothConeInitialized) {
                    smoothConeY[0] = tierY[0]; smoothConeR[0] = tierR[0] + 0.022f;
                    smoothConeY[1] = tierY[1]; smoothConeR[1] = tierR[1] + 0.030f;
                    smoothSkirtTopY = skirtTopY;
                    smoothSkirtBottomY = skirtBottomY;
                    smoothConeInitialized = true;
                }
                return;
            }
            int maxTiers = 0;
            foreach (Transform[] chain in skirtChains) {
                if (chain.Length > maxTiers) maxTiers = chain.Length;
            }
            tierCount = Mathf.Clamp(maxTiers, 2, 4);
            float slowAlpha = smoothConeInitialized ? (1f - Mathf.Exp(-dt / 1.25f)) : 1f;
            for (int tier = 0; tier < tierCount; tier++) {
                float sumY = 0f;
                float sumR = 0f;
                float maxR = 0.08f;
                int count = 0;
                foreach (Transform[] chain in skirtChains) {
                    int idx = Mathf.Min(tier, chain.Length - 1);
                    Vector3 rel = chain[idx].position - hips.position;
                    sumY += Vector3.Dot(rel, axis);
                    float r = Horizontal(rel, axis).magnitude;
                    sumR += r;
                    if (r > maxR) maxR = r;
                    count++;
                }
                float meanY = count > 0 ? sumY / count : 0f;
                float meanR = count > 0 ? sumR / count : maxR;
                tierY[tier] = meanY;
                tierR[tier] = maxR;

                // Balanced outer-skirt envelope: use symmetric mean radius across all 8 chains
                // + modest fabric thickness (2.2-3.2 cm), heavily low-pass filtered (tau=1.25s)
                // so SpringBone flutter NEVER feeds back into arm bones!
                float frac = tierCount > 1 ? (float)tier / (tierCount - 1) : 1f;
                float balancedPad = Mathf.Lerp(0.022f, 0.032f, frac);
                float targetConeR = meanR + balancedPad;
                smoothConeY[tier] = Mathf.Lerp(smoothConeY[tier], meanY, slowAlpha);
                smoothConeR[tier] = Mathf.Lerp(smoothConeR[tier], targetConeR, slowAlpha);
            }
            for (int i = 1; i < tierCount; i++) {
                if (tierY[i] > tierY[i - 1] - 0.01f) tierY[i] = tierY[i - 1] - 0.01f;
                if (tierR[i] < tierR[i - 1]) tierR[i] = tierR[i - 1];
                if (smoothConeY[i] > smoothConeY[i - 1] - 0.01f) smoothConeY[i] = smoothConeY[i - 1] - 0.01f;
                if (smoothConeR[i] < smoothConeR[i - 1]) smoothConeR[i] = smoothConeR[i - 1];
            }
            skirtTopY = tierY[0] + 0.03f;
            skirtBottomY = tierY[tierCount - 1] - 0.04f;
            smoothSkirtTopY = smoothConeY[0] + 0.030f;
            smoothSkirtBottomY = smoothConeY[tierCount - 1] - 0.045f;
            smoothConeInitialized = true;
        }

        private float SampleSkirtRadius(float y) {
            if (y >= tierY[0]) return tierR[0];
            if (y <= tierY[tierCount - 1]) return tierR[tierCount - 1];
            for (int i = 0; i < tierCount - 1; i++) {
                if (y <= tierY[i] && y >= tierY[i + 1]) {
                    float t = Mathf.InverseLerp(tierY[i], tierY[i + 1], y);
                    return Mathf.Lerp(tierR[i], tierR[i + 1], t);
                }
            }
            return tierR[tierCount - 1];
        }

        private float SampleSmoothSkirtConeRadius(float y) {
            if (y >= smoothConeY[0]) return smoothConeR[0];
            if (y <= smoothConeY[tierCount - 1]) return smoothConeR[tierCount - 1];
            for (int i = 0; i < tierCount - 1; i++) {
                if (y <= smoothConeY[i] && y >= smoothConeY[i + 1]) {
                    float t = Mathf.InverseLerp(smoothConeY[i], smoothConeY[i + 1], y);
                    return Mathf.Lerp(smoothConeR[i], smoothConeR[i + 1], t);
                }
            }
            return smoothConeR[tierCount - 1];
        }

        /// <summary>
        /// Continuous 3D outer-skirt cone SDF (exact Neon BunnyMaskRuntime formulation, ZERO cliff!).
        /// Used ONLY for distal hand / fingertip / mid-forearm — never elbows — so hands smoothly
        /// glide around the outside of pleated bell skirts with zero twitch or chicken-wing snaps.
        /// </summary>
        private float PointSkirtConeClearance(Vector3 pt, Vector3 axis, float limbRadius) {
            Vector3 rel = pt - hips.position;
            float y = Vector3.Dot(rel, axis);
            float radial = Horizontal(rel, axis).magnitude;
            float coneR = SampleSmoothSkirtConeRadius(y);
            float dr = radial - (coneR + limbRadius);
            float dy = 0f;
            if (y > smoothSkirtTopY) dy = y - smoothSkirtTopY;
            else if (y < smoothSkirtBottomY) dy = smoothSkirtBottomY - y;
            if (dy > 0f) {
                return dr < 0f ? dy : Mathf.Sqrt(dr * dr + dy * dy);
            }
            return dr;
        }

        private float ArmSkirtConeClearance(Transform lower, Transform hand, Vector3 axis, out Vector3 worstPt) {
            worstPt = hand != null ? hand.position : Vector3.zero;
            if (lower == null || hand == null || hips == null || skirtChains.Count == 0) return 1f;
            Vector3 handPos = hand.position;
            Vector3 fDir = SafeDir(handPos - lower.position, -axis);
            Vector3 tipPos = handPos + fDir * 0.052f;
            Vector3 midFore = Vector3.Lerp(lower.position, handPos, 0.55f);

            float best = PointSkirtConeClearance(handPos, axis, 0.024f);
            worstPt = handPos;
            float dTip = PointSkirtConeClearance(tipPos, axis, 0.020f);
            if (dTip < best) { best = dTip; worstPt = tipPos; }
            float dMid = PointSkirtConeClearance(midFore, axis, 0.020f);
            if (dMid < best) { best = dMid; worstPt = midFore; }
            return best;
        }

        private static float SmoothStep01(float x) {
            float t = Mathf.Clamp01(x);
            return t * t * (3f - 2f * t);
        }

        /// <summary>
        /// C1-continuous, static anatomical inner-body core radius (hips-local Y).
        /// ZERO step-function cliff at waist/skirtTopY and ZERO feedback from live moving SpringBones!
        /// </summary>
        private float SampleAnatomicalCoreRadius(float y) {
            if (y >= coreWaistY) {
                float u = SmoothStep01((y - coreWaistY) / Mathf.Max(0.05f, coreTopY - coreWaistY));
                return Mathf.Lerp(coreWaistR, coreChestR, u);
            }
            if (y >= corePelvisY) {
                float u = SmoothStep01((coreWaistY - y) / Mathf.Max(0.05f, coreWaistY - corePelvisY));
                return Mathf.Lerp(coreWaistR, corePelvisR, u);
            }
            float d = SmoothStep01((corePelvisY - y) / Mathf.Max(0.08f, corePelvisY - coreBottomY));
            return Mathf.Lerp(corePelvisR, corePelvisR * 0.92f, d);
        }

        /// <summary>
        /// Smooth inner-core-only clearance! Protects ONLY the solid anatomical ribcage/waist/pelvis
        /// with smooth vertical fade-outs at both top and bottom (never a discontinuous cliff).
        /// Keeps the entire outer pleated skirt bell 100% open so hands & cuffs naturally sweep and
        /// push the skirt SpringBone colliders with silky-smooth dance motion.
        /// </summary>
        private float PointInnerCoreClearance(Vector3 pt, float limbPad, Vector3 axis) {
            Vector3 rel = pt - hips.position;
            float y = Vector3.Dot(rel, axis);
            float radial = Horizontal(rel, axis).magnitude;
            float coreR = SampleAnatomicalCoreRadius(y);
            float dr = radial - (coreR + limbPad);
            if (y > coreTopY) {
                float dy = y - coreTopY;
                return dr < 0f ? Mathf.Min(0.5f, dy) : Mathf.Min(0.5f, Mathf.Sqrt(dr * dr + dy * dy));
            }
            if (y < coreBottomY) {
                float dy = coreBottomY - y;
                return dr < 0f ? Mathf.Min(0.5f, dy) : Mathf.Min(0.5f, Mathf.Sqrt(dr * dr + dy * dy));
            }
            return dr;
        }

        private bool IsHandInOuterSkirtZone(Transform hand, Vector3 axis) {
            if (hand == null || hips == null) return false;
            Vector3 rel = hand.position - hips.position;
            float y = Vector3.Dot(rel, axis);
            if (y > skirtTopY + 0.04f || y < skirtBottomY - 0.02f) return false;
            float radial = Horizontal(rel, axis).magnitude;
            float outerR = SampleSkirtRadius(y) + 0.08f;
            return radial <= outerR;
        }

        private float ArmCoreClearance(Transform upper, Transform lower, Transform hand, Vector3 axis, out Vector3 worstPt) {
            worstPt = hand != null ? hand.position : Vector3.zero;
            if (upper == null || lower == null || hand == null || hips == null) return 1f;
            Vector3 fDir = SafeDir(hand.position - lower.position, -axis);
            Vector3 midUpper = Vector3.Lerp(upper.position, lower.position, 0.62f);
            Vector3 midFore = Vector3.Lerp(lower.position, hand.position, 0.50f);
            Vector3 tipPos = hand.position + fDir * 0.045f;

            float sleevePad = Mathf.Clamp(armPadding * 0.65f, 0.014f, 0.028f);
            float handPad = 0.010f;

            float best = float.PositiveInfinity;
            float d;
            d = PointInnerCoreClearance(midUpper, sleevePad * 0.85f, axis);
            if (d < best) { best = d; worstPt = midUpper; }
            d = PointInnerCoreClearance(lower.position, sleevePad, axis);
            if (d < best) { best = d; worstPt = lower.position; }
            d = PointInnerCoreClearance(midFore, sleevePad * 0.78f, axis);
            if (d < best) { best = d; worstPt = midFore; }
            d = PointInnerCoreClearance(hand.position, handPad, axis);
            if (d < best) { best = d; worstPt = hand.position; }
            d = PointInnerCoreClearance(tipPos, handPad * 0.85f, axis);
            if (d < best) { best = d; worstPt = tipPos; }
            return best;
        }

        private float PointHeadClearance(Vector3 pt, float pad, out Vector3 worldNormal) {
            worldNormal = Vector3.right;
            if (head == null) return 1f;
            Quaternion q = head.rotation;
            Vector3 lp = Quaternion.Inverse(q) * (pt - head.position) - headDomeCenter;
            Vector3 e = new Vector3(headDomeRadii.x + pad, headDomeRadii.y + pad, headDomeRadii.z + pad);
            Vector3 u = new Vector3(lp.x / e.x, lp.y / e.y, lp.z / e.z);
            float k0 = u.magnitude;
            if (k0 < 1e-4f) {
                worldNormal = q * Vector3.right;
                return -Mathf.Min(e.x, Mathf.Min(e.y, e.z));
            }
            Vector3 grad = new Vector3(lp.x / (e.x * e.x), lp.y / (e.y * e.y), lp.z / (e.z * e.z));
            float k1 = grad.magnitude;
            worldNormal = q * (k1 > 1e-4f ? grad / k1 : u / k0);
            return k0 * (k0 - 1f) / Mathf.Max(1e-4f, k1);
        }

        private float ArmHeadClearance(Transform upper, Transform lower, Transform hand, out Vector3 worstPt, out Vector3 worstNormal) {
            worstPt = hand != null ? hand.position : Vector3.zero;
            worstNormal = Vector3.right;
            if (head == null || upper == null || lower == null || hand == null) return 1f;
            Vector3 fDir = SafeDir(hand.position - lower.position, Vector3.up);
            Vector3 midFore = Vector3.Lerp(lower.position, hand.position, 0.50f);
            Vector3 tip = hand.position + fDir * 0.045f;

            float best = float.PositiveInfinity;
            Vector3 n;
            float d;
            d = PointHeadClearance(lower.position, armPadding * 0.45f, out n);
            if (d < best) { best = d; worstPt = lower.position; worstNormal = n; }
            d = PointHeadClearance(midFore, armPadding * 0.40f, out n);
            if (d < best) { best = d; worstPt = midFore; worstNormal = n; }
            d = PointHeadClearance(hand.position, 0.014f, out n);
            if (d < best) { best = d; worstPt = hand.position; worstNormal = n; }
            d = PointHeadClearance(tip, 0.012f, out n);
            if (d < best) { best = d; worstPt = tip; worstNormal = n; }
            return best;
        }

        /// <summary>
        /// Computes a smooth, shoulder-only (UpperArm) parent-local correction delta for one arm:
        /// 1. Subtle pre-flare (smoothFlare) when hanging down near the skirt band (mirrors Neon),
        /// 2. Balanced outer-skirt cone clearance for distal hand/tip/midFore ONLY (never elbows!),
        /// 3. Inner anatomical torso core clearance for upper-arm/elbow/forearm,
        /// 4. Gentle inner hood/head dome clearance.
        /// NEVER rotates LowerArm (elbow) with unconstrained 3D FromToRotation!
        /// </summary>
        private Quaternion SolveArmDesiredDelta(Transform upper, Transform lower, Transform hand, int side,
                                                Vector3 axis, float dt, ref float smoothFlare) {
            if (upper == null || lower == null || hand == null || hips == null) return Quaternion.identity;
            Quaternion rawLocal = upper.localRotation;

            Vector3 right = SafeDir(Horizontal(character.GameObject.transform.right, axis), Vector3.right);
            Vector3 sideAxis = side < 0 ? -right : right;

            // 1. Gentle smooth pre-flare when arm hangs downward into the skirt band (disabled when waving high)
            Vector3 armVec = hand.position - upper.position;
            float armLen = Mathf.Max(0.15f, armVec.magnitude);
            float downness = Vector3.Dot(armVec / armLen, -axis);
            float handY = Vector3.Dot(hand.position - hips.position, axis);
            float lowerY = Vector3.Dot(lower.position - hips.position, axis);
            bool wavingHigh = handY > smoothSkirtTopY + 0.08f && lowerY > smoothSkirtTopY + 0.04f;

            float targetFlare = 0f;
            if (!wavingHigh && skirtChains.Count > 0) {
                float downFactor = SmoothStep01((downness - 0.35f) / 0.45f);
                float heightFactor = SmoothStep01((smoothSkirtTopY + 0.12f - handY) / 0.16f);
                targetFlare = downFactor * heightFactor;
            }
            if (dt > 0f) {
                smoothFlare = Mathf.Lerp(smoothFlare, targetFlare, 1f - Mathf.Exp(-10f * dt));
            }
            if (smoothFlare > 0.002f) {
                RotateBoneTowardPoint(upper, lower.position, lower.position + sideAxis * (0.036f * smoothFlare));
            }

            // 2. Balanced outer-skirt cone clearance for distal hand/tip/midFore ONLY (zero elbow cliff!)
            if (!wavingHigh && skirtChains.Count > 0) {
                const float targetSkirtClr = 0.012f;
                for (int i = 0; i < 8; i++) {
                    Vector3 wp;
                    float clr = ArmSkirtConeClearance(lower, hand, axis, out wp);
                    if (clr >= targetSkirtClr) break;
                    Vector3 radOut = SafeDir(Horizontal(wp - hips.position, axis), sideAxis);
                    Vector3 esc = SafeDir(radOut * 0.58f + sideAxis * 0.42f, sideAxis);
                    float def = Mathf.Min(0.09f, (targetSkirtClr - clr) * 0.90f + 0.003f);
                    RotateBoneTowardPoint(upper, wp, wp + esc * def);
                }
            }

            // 3. Smooth inner anatomical torso/pelvis core safety
            const float targetCoreClr = 0.004f;
            for (int i = 0; i < 6; i++) {
                Vector3 wp;
                float clr = ArmCoreClearance(upper, lower, hand, axis, out wp);
                if (clr >= targetCoreClr) break;
                Vector3 radOut = SafeDir(Horizontal(wp - hips.position, axis), sideAxis);
                Vector3 esc = SafeDir(radOut * 0.75f + sideAxis * 0.25f, sideAxis);
                float def = Mathf.Min(0.06f, (targetCoreClr - clr) * 0.85f + 0.002f);
                RotateBoneTowardPoint(upper, wp, wp + esc * def);
            }

            // 4. Gentle inner hood/head dome safety
            const float targetHeadClr = 0.006f;
            for (int i = 0; i < 5; i++) {
                Vector3 wp, wn;
                float clr = ArmHeadClearance(upper, lower, hand, out wp, out wn);
                if (clr >= targetHeadClr) break;
                Vector3 esc = SafeDir(wn * 0.72f + sideAxis * 0.28f, sideAxis);
                float def = Mathf.Min(0.06f, (targetHeadClr - clr) * 0.85f + 0.002f);
                RotateBoneTowardPoint(upper, wp, wp + esc * def);
            }

            Quaternion solvedLocal = upper.localRotation;
            upper.localRotation = rawLocal; // Restore raw animator pose before temporal smoothing!

            Quaternion delta = solvedLocal * Quaternion.Inverse(rawLocal);
            float ang = Quaternion.Angle(Quaternion.identity, delta);
            const float maxCorrAngle = 38.0f;
            if (ang > maxCorrAngle) {
                delta = Quaternion.Slerp(Quaternion.identity, delta, maxCorrAngle / ang);
            }
            return delta;
        }

        private Quaternion SmoothUpdateDelta(Quaternion current, Quaternion desired, float dt, out float stepDeg) {
            float curAng = Quaternion.Angle(Quaternion.identity, current);
            float desAng = Quaternion.Angle(Quaternion.identity, desired);
            bool increasing = desAng > curAng;
            float speed = increasing ? 16.0f : 9.0f;
            float maxDegPerSec = increasing ? 210.0f : 145.0f;
            float alpha = 1f - Mathf.Exp(-speed * dt);
            Quaternion blended = Quaternion.Slerp(current, desired, alpha);
            Quaternion next = Quaternion.RotateTowards(current, blended, maxDegPerSec * dt);
            stepDeg = Quaternion.Angle(current, next);
            return next;
        }

        public void ApplyOnLateUpdate(float dt) {
            UpdateSafeLookAtWeight(dt);
            UpdateSecondaryLiveliness(dt);
            if (hips == null || vrmInstance == null || character == null || character.GameObject == null) return;

            Vector3 axis = SafeDir(hips.up, Vector3.up);
            UpdateLiveSkirtCone(axis, dt);

            // 1. Measure TRUE raw Animator clearance BEFORE any safe-pose modification!
            Vector3 rp;
            float rsl = ArmCoreClearance(leftUpperArm, leftLowerArm, leftHand, axis, out rp);
            float rsr = ArmCoreClearance(rightUpperArm, rightLowerArm, rightHand, axis, out rp);
            float curRaw = Mathf.Min(rsl, rsr);
            if (curRaw < rawMinCoreClr) rawMinCoreClr = curRaw;

            float rskl = ArmSkirtConeClearance(leftLowerArm, leftHand, axis, out rp);
            float rskr = ArmSkirtConeClearance(rightLowerArm, rightHand, axis, out rp);
            float curRawSk = Mathf.Min(rskl, rskr);
            if (curRawSk < rawMinSkirtClr) rawMinSkirtClr = curRawSk;

            // 2. Solve smooth shoulder-only desired deltas (restoring raw pose internally)
            Quaternion desL = SolveArmDesiredDelta(leftUpperArm, leftLowerArm, leftHand, -1, axis, dt, ref smoothFlareL);
            Quaternion desR = SolveArmDesiredDelta(rightUpperArm, rightLowerArm, rightHand, 1, axis, dt, ref smoothFlareR);

            // 3. Apply temporal exponential damping + angular rate limit (ZERO 1-frame pops/twitches!)
            float stepL, stepR;
            smoothDeltaL = SmoothUpdateDelta(smoothDeltaL, desL, dt, out stepL);
            smoothDeltaR = SmoothUpdateDelta(smoothDeltaR, desR, dt, out stepR);
            if (stepL > maxFrameStepDeg) maxFrameStepDeg = stepL;
            if (stepR > maxFrameStepDeg) maxFrameStepDeg = stepR;

            if (leftUpperArm != null) {
                leftUpperArm.localRotation = smoothDeltaL * leftUpperArm.localRotation;
                lastWrittenLocalL = leftUpperArm.localRotation;
                hasWrittenL = true;
                float degL = Quaternion.Angle(Quaternion.identity, smoothDeltaL);
                if (degL > maxArmCorrectionDeg) maxArmCorrectionDeg = degL;
            }
            if (rightUpperArm != null) {
                rightUpperArm.localRotation = smoothDeltaR * rightUpperArm.localRotation;
                lastWrittenLocalR = rightUpperArm.localRotation;
                hasWrittenR = true;
                float degR = Quaternion.Angle(Quaternion.identity, smoothDeltaR);
                if (degR > maxArmCorrectionDeg) maxArmCorrectionDeg = degR;
            }

            if (IsHandInOuterSkirtZone(leftHand, axis) || IsHandInOuterSkirtZone(rightHand, axis)) {
                handSkirtTouchFrames++;
            }

            Vector3 p, n;
            float sl = ArmCoreClearance(leftUpperArm, leftLowerArm, leftHand, axis, out p);
            float sr = ArmCoreClearance(rightUpperArm, rightLowerArm, rightHand, axis, out p);
            float curS = Mathf.Min(sl, sr);
            if (curS < postMinCoreClr) postMinCoreClr = curS;
            if (curS < 0f) coreClipFrames++;

            float skl = ArmSkirtConeClearance(leftLowerArm, leftHand, axis, out p);
            float skr = ArmSkirtConeClearance(rightLowerArm, rightHand, axis, out p);
            float curSk = Mathf.Min(skl, skr);
            if (curSk < postMinSkirtClr) postMinSkirtClr = curSk;
            if (curSk < 0f) skirtClipFrames++;

            float hl = ArmHeadClearance(leftUpperArm, leftLowerArm, leftHand, out p, out n);
            float hr = ArmHeadClearance(rightUpperArm, rightLowerArm, rightHand, out p, out n);
            float curH = Mathf.Min(hl, hr);
            if (curH < postMinHeadClr) postMinHeadClr = curH;
            if (curH < 0f) headClipFrames++;
            framesProcessed++;
        }

        public void EnforcePostLateUpdate() {
            // Re-apply the EXACT SAME cached smoothed delta ONLY if Warudo overwrote UpperArm
            // between OnLateUpdate and OnPostLateUpdate — NEVER double-solve or stack deltas!
            if (leftUpperArm != null && hasWrittenL && Quaternion.Angle(leftUpperArm.localRotation, lastWrittenLocalL) > 0.05f) {
                leftUpperArm.localRotation = smoothDeltaL * leftUpperArm.localRotation;
                lastWrittenLocalL = leftUpperArm.localRotation;
            }
            if (rightUpperArm != null && hasWrittenR && Quaternion.Angle(rightUpperArm.localRotation, lastWrittenLocalR) > 0.05f) {
                rightUpperArm.localRotation = smoothDeltaR * rightUpperArm.localRotation;
                lastWrittenLocalR = rightUpperArm.localRotation;
            }
            ClampEyeBonesSafe(7.5f);
            ApplyNaturalAutoBlink();
        }
    }
}
