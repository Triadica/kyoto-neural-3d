#include <metal_stdlib>
using namespace metal;

struct CameraPose {
    float4 pos;
    float4 forward;
    float4 right;
    float4 up;
};

struct FrameUniforms {
    uint width;
    uint height;
    uint boxCount;
    uint triCount;
    uint viewMode;     // 0=Traditional 3D, 1=Depth, 2=Normal+Semantic, 3=Neural Render
    uint splitScreen;  // 0=off, 1=Left Traditional 3D / Right Neural
    uint neuralReady;  // 1 if live frame received from Python neural server
    uint styleIdx;     // 0=Rainy Neon, 1=Snowy, 2=Sunset Sakura, 3=Ukiyo-e Ink
    float time;
    float fov;
    uint neuralW;
    uint neuralH;
    float neuralBlend; // 0..1 smooth crossfade from prev AI frame to curr AI frame
    uint hasPrevAi;    // 1 if prev AI frame buffer is valid
    uint _pad0;
    uint _pad1;
    CameraPose currCam;
    CameraPose aiCurrCam;
    CameraPose aiPrevCam;
};

struct GpuBox {
    float4 minP;  // xyz = min, w = semantic_id
    float4 maxP;  // xyz = max, w = roof_slope
    float4 color; // rgb = albedo, w = emissive
};

struct GpuTri {
    float4 v0;     // xyz = p0, w = semantic_id
    float4 v1;
    float4 v2;
    float4 normal;
};

struct Hit {
    float t;
    float3 normal;
    float3 albedo;
    float semantic;
    float emissive;
};

inline float2 intersectAABB(float3 ro, float3 invRd, float3 bmin, float3 bmax, thread float3& outNormal) {
    float3 t0 = (bmin - ro) * invRd;
    float3 t1 = (bmax - ro) * invRd;
    float3 tsmall = min(t0, t1);
    float3 tbig   = max(t0, t1);

    float tNear = max(max(tsmall.x, tsmall.y), tsmall.z);
    float tFar  = min(min(tbig.x, tbig.y), tbig.z);

    if (tNear > tFar || tFar < 0.0f) {
        return float2(-1.0f, -1.0f);
    }

    float3 n = float3(0.0f, 1.0f, 0.0f);
    if (tNear == tsmall.x) n = float3(invRd.x > 0.0f ? -1.0f : 1.0f, 0.0f, 0.0f);
    else if (tNear == tsmall.y) n = float3(0.0f, invRd.y > 0.0f ? -1.0f : 1.0f, 0.0f);
    else n = float3(0.0f, 0.0f, invRd.z > 0.0f ? -1.0f : 1.0f);
    outNormal = n;
    return float2(tNear, tFar);
}

inline float intersectTri(float3 ro, float3 rd, float3 v0, float3 v1, float3 v2) {
    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float3 p  = cross(rd, e2);
    float det = dot(e1, p);
    if (fabs(det) < 1e-6f) return -1.0f;
    float invDet = 1.0f / det;
    float3 tvec = ro - v0;
    float u = dot(tvec, p) * invDet;
    if (u < 0.0f || u > 1.0f) return -1.0f;
    float3 q = cross(tvec, e1);
    float v = dot(rd, q) * invDet;
    if (v < 0.0f || u + v > 1.0f) return -1.0f;
    float t = dot(e2, q) * invDet;
    return (t > 0.01f) ? t : -1.0f;
}

inline float3 semanticColor(float sem) {
    int s = int(round(sem));
    switch (s) {
        case 1: return float3(0.38f, 0.38f, 0.42f);
        case 2: return float3(0.75f, 0.42f, 0.24f);
        case 3: return float3(0.22f, 0.30f, 0.56f);
        case 4: return float3(0.92f, 0.24f, 0.20f);
        case 5: return float3(0.14f, 0.58f, 0.88f);
        case 6: return float3(0.68f, 0.56f, 0.32f);
        case 7: return float3(0.96f, 0.54f, 0.74f);
        case 8: return float3(1.00f, 0.88f, 0.22f);
        default: return float3(0.16f, 0.24f, 0.42f);
    }
}

inline float hash12(float2 p) {
    float3 p3 = fract(float3(p.x, p.y, p.x) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

inline float hash13(float3 p3) {
    p3 = fract(p3 * 0.1031f);
    p3 += dot(p3, p3.zyx + 31.32f);
    return fract((p3.x + p3.y) * p3.z);
}

inline float valueNoise3(float3 p) {
    float3 i = floor(p);
    float3 f = fract(p);
    f = f * f * (3.0f - 2.0f * f);
    float n000 = hash13(i);
    float n100 = hash13(i + float3(1, 0, 0));
    float n010 = hash13(i + float3(0, 1, 0));
    float n110 = hash13(i + float3(1, 1, 0));
    float n001 = hash13(i + float3(0, 0, 1));
    float n101 = hash13(i + float3(1, 0, 1));
    float n011 = hash13(i + float3(0, 1, 1));
    float n111 = hash13(i + float3(1, 1, 1));
    return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
               mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
}

inline float3 acesFilm(float3 x) {
    float3 num = x * (x * 2.51f + float3(0.03f));
    float3 den = x * (x * 2.43f + float3(0.59f)) + float3(0.14f);
    return clamp(num / den, 0.0f, 1.0f);
}

/// Per-channel ACES clips bright emissives (orange lanterns, shoji glow) to flat white, which also
/// starves the diffusion model of hue cues. Above ~1.0 luminance, blend to a hue-preserving curve.
inline float3 toneMapHuePreserving(float3 x) {
    float3 perChannel = acesFilm(x);
    float lum = dot(x, float3(0.2126f, 0.7152f, 0.0722f));
    if (lum < 0.8f) return perChannel;
    float mappedLum = acesFilm(float3(lum)).x;
    float3 huePres = x * (mappedLum / max(lum, 1e-4f));
    float peak = max(max(huePres.r, huePres.g), huePres.b);
    if (peak > 1.0f) huePres /= peak;
    // Keep a little white-hot core so glows still read as light sources
    huePres = mix(huePres, perChannel, 0.22f);
    return mix(perChannel, huePres, smoothstep(0.8f, 3.0f, lum));
}

struct BvhNode {
    packed_float3 bmin;
    uint leftFirst;  // leaf: first prim ref; interior: left child (right = left + 1)
    packed_float3 bmax;
    uint count;      // > 0 => leaf
};

inline bool rayHitsNode(float3 ro, float3 invRd, BvhNode n, float tMax) {
    float3 t0 = (float3(n.bmin) - ro) * invRd;
    float3 t1 = (float3(n.bmax) - ro) * invRd;
    float3 ts = min(t0, t1);
    float3 tb = max(t0, t1);
    float tn = max(max(ts.x, ts.y), ts.z);
    float tf = min(min(tb.x, tb.y), tb.z);
    return tf >= max(tn, 0.0f) && tn < tMax;
}

inline Hit traceScene(float3 ro, float3 rd, device const GpuBox* boxes, uint boxCount, device const GpuTri* tris, uint triCount,
                      device const BvhNode* nodes, device const uint* primIdx, float maxDist) {
    float3 invRd = 1.0f / select(rd, float3(1e-6f), fabs(rd) < 1e-6f);
    Hit best;
    best.t = maxDist;
    best.normal = float3(0.0f, 1.0f, 0.0f);
    best.albedo = float3(0.0f);
    best.semantic = 0.0f;
    best.emissive = 0.0f;

    if (rd.y < -1e-4f) {
        float tG = -ro.y / rd.y;
        if (tG > 0.02f && tG < best.t) {
            float3 hp = ro + rd * tG;
            best.t = tG;
            best.normal = float3(0.0f, 1.0f, 0.0f);
            float2 stoneCell = floor(hp.xz * 2.4f);
            float2 stoneF = fract(hp.xz * 2.4f);
            float grout = (stoneF.x < 0.06f || stoneF.y < 0.06f) ? 0.65f : 1.0f;
            float cobble = (0.84f + 0.16f * hash12(stoneCell)) * grout;
            bool onStreet = fabs(hp.x) < 5.5f;
            best.albedo = onStreet ? float3(0.18f, 0.18f, 0.19f) * cobble : float3(0.24f, 0.25f, 0.22f) * cobble;
            best.semantic = 1.0f;
        }
    }

    // Closest-hit BVH traversal; prim refs >= boxCount are triangles (skipped when triCount == 0)
    uint stack[32];
    uint sp = 0u;
    stack[sp++] = 0u;
    while (sp > 0u) {
        BvhNode node = nodes[stack[--sp]];
        if (!rayHitsNode(ro, invRd, node, best.t)) continue;
        if (node.count == 0u) {
            stack[sp++] = node.leftFirst + 1u;
            stack[sp++] = node.leftFirst;
            continue;
        }
        for (uint k = 0u; k < node.count; k++) {
            uint p = primIdx[node.leftFirst + k];
            if (p < boxCount) {
                GpuBox b = boxes[p];
                float3 n;
                float2 hit = intersectAABB(ro, invRd, b.minP.xyz, b.maxP.xyz, n);
                if (hit.x > 0.02f && hit.x < best.t) {
                    best.t = hit.x;
                    best.normal = n;
                    best.albedo = b.color.rgb;
                    best.semantic = b.minP.w;
                    best.emissive = b.color.w;
                }
            } else if (triCount > 0u) {
                GpuTri tr = tris[p - boxCount];
                float t = intersectTri(ro, rd, tr.v0.xyz, tr.v1.xyz, tr.v2.xyz);
                if (t > 0.02f && t < best.t) {
                    best.t = t;
                    best.normal = (dot(tr.normal.xyz, rd) < 0.0f) ? tr.normal.xyz : -tr.normal.xyz;
                    best.semantic = tr.v0.w;
                    if (best.semantic > 6.5f && best.semantic < 7.5f) {
                        best.albedo = float3(0.96f, 0.70f, 0.80f); // procedural sakura crown mesh
                        best.emissive = 0.12f;
                    } else {
                        best.albedo = (best.semantic > 2.5f) ? float3(0.18f, 0.20f, 0.24f) : float3(0.45f, 0.36f, 0.28f);
                        best.emissive = 0.0f;
                    }
                }
            }
        }
    }
    return best;
}

inline bool isShadowed(float3 ro, float3 rd, device const GpuBox* boxes, uint boxCount,
                       device const GpuTri* tris, uint triCount,
                       device const BvhNode* nodes, device const uint* primIdx, float maxDist) {
    float3 invRd = 1.0f / select(rd, float3(1e-6f), fabs(rd) < 1e-6f);
    uint stack[32];
    uint sp = 0u;
    stack[sp++] = 0u;
    while (sp > 0u) {
        BvhNode node = nodes[stack[--sp]];
        if (!rayHitsNode(ro, invRd, node, maxDist)) continue;
        if (node.count == 0u) {
            stack[sp++] = node.leftFirst + 1u;
            stack[sp++] = node.leftFirst;
            continue;
        }
        for (uint k = 0u; k < node.count; k++) {
            uint p = primIdx[node.leftFirst + k];
            if (p >= boxCount) {
                if (triCount == 0u) continue;
                GpuTri tr = tris[p - boxCount];
                float t = intersectTri(ro, rd, tr.v0.xyz, tr.v1.xyz, tr.v2.xyz);
                if (t > 0.04f && t < maxDist) return true;
                continue;
            }
            GpuBox b = boxes[p];
            float3 n;
            float2 hit = intersectAABB(ro, invRd, b.minP.xyz, b.maxP.xyz, n);
            if (hit.x > 0.04f && hit.x < maxDist) return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Pass 1: 2K (1440p) Raytraced Kyoto G-Buffer (Real Shadows + Contact AO + Reflections!)
// ---------------------------------------------------------------------------
kernel void renderKyotoGBuffer(
    device const GpuBox* boxes                [[buffer(0)]],
    device const GpuTri* tris                 [[buffer(1)]],
    constant FrameUniforms& u                 [[buffer(2)]],
    device const BvhNode* bvhNodes            [[buffer(3)]],
    device const uint* primIdx                [[buffer(4)]],
    texture2d<float, access::write> colorTex  [[texture(0)]],
    texture2d<float, access::write> depthNorm [[texture(1)]],
    texture2d<float, access::write> semTex    [[texture(2)]], // rgb=semantic, a=world hitT (0=sky)
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    float aspect = float(u.width) / float(u.height);
    float halfH  = tan(u.fov * 0.5f);
    float halfW  = halfH * aspect;
    float ndcX   = (float(gid.x) + 0.5f) / float(u.width) * 2.0f - 1.0f;
    float ndcY   = 1.0f - (float(gid.y) + 0.5f) / float(u.height) * 2.0f;
    float3 ro    = u.currCam.pos.xyz;
    float3 rd    = normalize(u.currCam.forward.xyz + u.currCam.right.xyz * (ndcX * halfW) + u.currCam.up.xyz * (ndcY * halfH));

    Hit best = traceScene(ro, rd, boxes, u.boxCount, tris, u.triCount, bvhNodes, primIdx, 240.0f);

    float3 skyBot, skyTop, sunDir, sunCol, ambGround, ambSky;
    float nightFactor = 0.0f;
    float snowFactor = 0.0f;

    if (u.styleIdx == 0u) {
        skyBot = float3(0.055f, 0.065f, 0.12f);
        skyTop = float3(0.010f, 0.015f, 0.038f);
        sunDir = normalize(float3(-0.3f, 0.55f, 0.78f));
        sunCol = float3(0.16f, 0.22f, 0.38f);
        ambGround = float3(0.04f, 0.03f, 0.025f);
        ambSky = float3(0.05f, 0.07f, 0.14f);
        nightFactor = 1.0f;
    } else if (u.styleIdx == 1u) {
        skyBot = float3(0.76f, 0.84f, 0.94f);
        skyTop = float3(0.28f, 0.46f, 0.74f);
        sunDir = normalize(float3(0.55f, 0.52f, -0.65f));
        sunCol = float3(1.15f, 1.12f, 1.08f);
        ambGround = float3(0.32f, 0.36f, 0.44f);
        ambSky = float3(0.48f, 0.56f, 0.68f);
        snowFactor = 1.0f;
    } else if (u.styleIdx == 2u) {
        skyBot = float3(0.95f, 0.52f, 0.28f);
        skyTop = float3(0.18f, 0.22f, 0.46f);
        sunDir = normalize(float3(0.35f, 0.24f, 0.90f));
        sunCol = float3(1.65f, 0.86f, 0.42f);
        ambGround = float3(0.16f, 0.10f, 0.09f);
        ambSky = float3(0.36f, 0.24f, 0.28f);
        nightFactor = 0.25f;
    } else {
        skyBot = float3(0.84f, 0.74f, 0.58f);
        skyTop = float3(0.08f, 0.16f, 0.34f);
        sunDir = normalize(float3(0.50f, 0.45f, -0.74f));
        sunCol = float3(1.10f, 0.92f, 0.70f);
        ambGround = float3(0.18f, 0.16f, 0.15f);
        ambSky = float3(0.26f, 0.30f, 0.40f);
        nightFactor = 0.35f;
    }

    float3 skyCol = mix(skyBot, skyTop, clamp(pow(max(rd.y, 0.0f), 0.65f), 0.0f, 1.0f));
    float mtnH = 0.06f + 0.045f * sin(atan2(rd.x, rd.z) * 3.5f + 1.1f) + 0.02f * sin(atan2(rd.x, rd.z) * 9.0f);
    if (rd.y >= 0.0f && rd.y < mtnH) {
        skyCol = mix(skyBot * 0.42f, skyCol, smoothstep(mtnH - 0.012f, mtnH, rd.y));
    }

    float3 tradCol;
    float normDepth = 0.0f;
    float worldHitT = 0.0f;
    float3 encNormal = float3(0.5f, 0.5f, 1.0f);

    if (best.t < 239.0f) {
        worldHitT = best.t;
        float3 hp = ro + rd * best.t;
        float ndl = max(dot(best.normal, sunDir), 0.0f);
        float hemi = 0.5f + 0.5f * best.normal.y;
        float3 ambient = mix(ambGround, ambSky, hemi);

        float3 baseCol = best.albedo;
        float3 extraGlow = best.albedo * best.emissive * (1.2f + 1.8f * nightFactor);
        int sem = int(round(best.semantic));

        if (sem == 2 && fabs(best.normal.y) < 0.5f) {
            float along = hp.z + hp.x;
            float slat = 0.70f + 0.30f * smoothstep(0.32f, 0.68f, fract(along * 6.5f));
            float plank = 0.92f + 0.08f * sin(hp.y * 12.0f);
            baseCol *= slat * plank;
            float winU = fract(along * 0.42f);
            float winY1 = (hp.y > 0.65f && hp.y < 2.25f) ? 1.0f : 0.0f;
            float winY2 = (hp.y > 3.65f && hp.y < 4.95f) ? 1.0f : 0.0f;
            float inWin = (winU > 0.16f && winU < 0.84f) ? max(winY1, winY2 * 0.75f) : 0.0f;
            if (inWin > 0.1f) {
                float gridX = fract(along * 3.0f);
                float gridY = fract(hp.y * 2.2f);
                float mullion = (gridX < 0.14f || gridY < 0.14f) ? 0.15f : 1.0f;
                float roomRnd = hash12(floor(float2(along * 0.42f, hp.y * 0.4f)));
                float lit = (roomRnd > 0.25f) ? (0.35f + 1.35f * nightFactor) : 0.08f;
                extraGlow += float3(1.0f, 0.58f, 0.20f) * inWin * mullion * lit;
            }
        } else if (sem == 3) {
            float rib = 0.78f + 0.22f * sin((hp.z + hp.x) * 16.0f);
            baseCol *= rib;
            if (snowFactor > 0.5f && best.normal.y > 0.4f) {
                baseCol = mix(baseCol, float3(0.92f, 0.95f, 1.0f), 0.88f);
            }
        } else if (sem == 4) {
            if (nightFactor > 0.3f && hp.y > 1.5f) {
                float uplight = exp(-fabs(hp.y - 12.0f) * 0.08f) * nightFactor;
                extraGlow += float3(0.95f, 0.56f, 0.24f) * uplight * 0.42f;
            }
        } else if (sem == 7) {
            // Clustered blossom texture so the diffusion model reads a flowering canopy, not a flat pink wall
            float clusters = valueNoise3(hp * 2.6f) * 0.62f + valueNoise3(hp * 6.8f + 17.0f) * 0.38f;
            float clump = smoothstep(0.38f, 0.70f, clusters);
            baseCol = mix(float3(0.20f, 0.14f, 0.15f), baseCol, 0.18f + 0.82f * clump);
            extraGlow *= 0.12f + 0.88f * clump;
            float speck = step(0.86f, hash13(floor(hp * 16.0f))) * clump;
            baseCol = mix(baseCol, float3(1.0f, 0.93f, 0.96f), speck * 0.45f);
            if (snowFactor > 0.5f && best.normal.y > 0.4f) {
                baseCol = mix(baseCol, float3(0.92f, 0.95f, 1.0f), 0.6f * clump);
            }
        } else if (sem == 1) {
            if (snowFactor > 0.5f) {
                float snowMask = smoothstep(2.6f, 5.2f, fabs(hp.x));
                baseCol = mix(baseCol, float3(0.88f, 0.92f, 0.98f), 0.35f + 0.55f * snowMask);
            }
            if (nightFactor > 0.3f && fabs(hp.x) < 6.0f) {
                float distToLanternRow = fabs(fabs(hp.x) - 4.6f);
                float lanternWave = 0.55f + 0.45f * sin(hp.z * 0.95f);
                float wetPool = exp(-distToLanternRow * 0.65f) * lanternWave * nightFactor;
                float wetNoise = 0.72f + 0.28f * sin(hp.z * 8.0f + hp.x * 6.0f);
                extraGlow += float3(1.0f, 0.50f, 0.16f) * wetPool * wetNoise * 0.44f;
                float centerSpec = exp(-fabs(hp.x) * 0.45f) * smoothstep(-35.0f, 12.0f, hp.z) * nightFactor;
                extraGlow += float3(0.55f, 0.38f, 0.26f) * centerSpec * 0.24f;
            }
        } else if (sem == 5) {
            float wave = 0.5f + 0.5f * sin(hp.x * 2.2f + u.time * 2.2f + hp.z * 1.4f);
            baseCol = mix(baseCol, skyBot * 0.95f + float3(0.18f, 0.10f, 0.04f) * nightFactor, 0.38f + 0.20f * wave);
        }

        if (nightFactor > 0.3f && fabs(hp.x) < 6.5f && hp.y < 5.0f) {
            float bounce = exp(-hp.y * 0.42f) * nightFactor;
            ambient += float3(0.24f, 0.11f, 0.04f) * bounce;
        }

        // Real raytraced sun/moon shadow + 3-ray eaves/corner contact Ambient Occlusion (utilizes M5 Max GPU!)
        float3 surfO = hp + best.normal * 0.05f;
        float shadow = (ndl > 0.01f && isShadowed(surfO, sunDir, boxes, u.boxCount, tris, u.triCount, bvhNodes, primIdx, 85.0f)) ? 0.28f : 1.0f;
        float ao = 1.0f;
        if (best.t < 75.0f) {
            float3 t1 = normalize(fabs(best.normal.y) < 0.9f ? cross(best.normal, float3(0.0f, 1.0f, 0.0f)) : cross(best.normal, float3(1.0f, 0.0f, 0.0f)));
            float3 t2 = cross(best.normal, t1);
            float occ = 0.0f;
            occ += isShadowed(surfO, normalize(best.normal + t1 * 0.65f), boxes, u.boxCount, tris, u.triCount, bvhNodes, primIdx, 2.8f) ? 0.20f : 0.0f;
            occ += isShadowed(surfO, normalize(best.normal - t1 * 0.65f), boxes, u.boxCount, tris, u.triCount, bvhNodes, primIdx, 2.8f) ? 0.20f : 0.0f;
            occ += isShadowed(surfO, normalize(best.normal + t2 * 0.65f), boxes, u.boxCount, tris, u.triCount, bvhNodes, primIdx, 2.8f) ? 0.20f : 0.0f;
            ao = 1.0f - occ;
        }

        tradCol = baseCol * (ambient * ao + sunCol * ndl * shadow * 0.98f) + extraGlow;

        // True raytraced secondary reflections on Shirakawa canal water & rainy-night wet cobblestones!
        if ((sem == 5 || (sem == 1 && nightFactor > 0.45f && fabs(hp.x) < 5.6f)) && best.t < 70.0f) {
            float ripple = 0.016f * sin(hp.x * 5.0f + u.time * 2.5f) * cos(hp.z * 4.0f - u.time * 1.8f);
            float3 reflN = normalize(best.normal + float3(ripple, 0.0f, ripple * 0.8f));
            float3 reflD = reflect(rd, reflN);
            Hit rHit = traceScene(surfO, reflD, boxes, u.boxCount, tris, 0u, bvhNodes, primIdx, 95.0f);
            float3 reflCol = skyBot;
            if (rHit.t < 94.0f) {
                float rNdl = max(dot(rHit.normal, sunDir), 0.0f);
                reflCol = rHit.albedo * (ambSky + sunCol * rNdl * 0.7f) + rHit.albedo * rHit.emissive * (1.3f + 1.8f * nightFactor);
            }
            float fresnel = pow(1.0f - max(dot(-rd, reflN), 0.0f), 3.0f);
            float reflAmt = (sem == 5) ? (0.42f + 0.45f * fresnel) : (0.18f + 0.34f * fresnel);
            tradCol = mix(tradCol, reflCol, clamp(reflAmt, 0.0f, 0.82f));
        }

        float fogDensity = (nightFactor > 0.5f) ? 0.0072f : 0.0042f;
        float fog = 1.0f - exp(-best.t * fogDensity);
        tradCol = mix(tradCol, skyBot, clamp(fog, 0.0f, 0.84f));

        normDepth = clamp(1.0f - log(1.0f + best.t * 0.12f) / 3.4f, 0.0f, 1.0f);
        encNormal = best.normal * 0.5f + 0.5f;
    } else {
        tradCol = skyCol;
        normDepth = 0.0f;
        worldHitT = 0.0f;
    }

    float3 srgbCol = pow(toneMapHuePreserving(tradCol * 1.15f), float3(1.0f / 2.2f));
    colorTex.write(float4(clamp(srgbCol, 0.0f, 1.0f), 1.0f), gid);
    depthNorm.write(float4(encNormal, normDepth), gid);
    semTex.write(float4(semanticColor(best.semantic), worldHitT), gid);
}

inline float4 sampleNeuralBilinearRGBA(device const uchar4* buf, uint nw, uint nh, float2 uv) {
    float2 p = clamp(uv, 0.0f, 1.0f) * float2(float(nw - 1u), float(nh - 1u));
    uint2 p0 = uint2(floor(p));
    uint2 p1 = min(p0 + uint2(1u, 1u), uint2(nw - 1u, nh - 1u));
    float2 f = fract(p);

    float4 c00 = float4(buf[p0.y * nw + p0.x]) / 255.0f;
    float4 c10 = float4(buf[p0.y * nw + p1.x]) / 255.0f;
    float4 c01 = float4(buf[p1.y * nw + p0.x]) / 255.0f;
    float4 c11 = float4(buf[p1.y * nw + p1.x]) / 255.0f;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

/// Joint bilateral upsampling: weights the 4 bilinear taps by agreement between each AI texel's captured
/// Depth8 and this display pixel's exact depth, so AI silhouettes snap to full-resolution geometry edges.
inline float3 sampleNeuralDepthGuided(device const uchar4* buf, uint nw, uint nh, float2 uv, float expectedDepth,
                                      thread float& outDepthDiff) {
    float2 p = clamp(uv, 0.0f, 1.0f) * float2(float(nw - 1u), float(nh - 1u));
    uint2 p0 = uint2(floor(p));
    uint2 p1 = min(p0 + uint2(1u, 1u), uint2(nw - 1u, nh - 1u));
    float2 f = fract(p);

    float4 c00 = float4(buf[p0.y * nw + p0.x]) / 255.0f;
    float4 c10 = float4(buf[p0.y * nw + p1.x]) / 255.0f;
    float4 c01 = float4(buf[p1.y * nw + p0.x]) / 255.0f;
    float4 c11 = float4(buf[p1.y * nw + p1.x]) / 255.0f;

    float4 bw = float4((1.0f - f.x) * (1.0f - f.y), f.x * (1.0f - f.y), (1.0f - f.x) * f.y, f.x * f.y);
    float4 dd = fabs(float4(c00.a, c10.a, c01.a, c11.a) - expectedDepth);
    float4 w = bw * (exp(-dd * dd * (1.0f / (2.0f * 0.035f * 0.035f))) + 1e-4f);
    float sw = w.x + w.y + w.z + w.w;
    outDepthDiff = dot(dd, w) / sw;
    return (c00.rgb * w.x + c10.rgb * w.y + c01.rgb * w.z + c11.rgb * w.w) / sw;
}

/// Contrast-Adaptive Sharpening (CAS-style 5-tap) around an already-filtered center color
inline float3 sharpenNeuralCAS(device const uchar4* buf, uint nw, uint nh, float2 uv, float3 c, float sharpen) {
    float2 texel = float2(1.0f / float(nw), 1.0f / float(nh));
    float3 n = sampleNeuralBilinearRGBA(buf, nw, nh, uv + float2(0.0f, -texel.y)).rgb;
    float3 s = sampleNeuralBilinearRGBA(buf, nw, nh, uv + float2(0.0f,  texel.y)).rgb;
    float3 w = sampleNeuralBilinearRGBA(buf, nw, nh, uv + float2(-texel.x, 0.0f)).rgb;
    float3 e = sampleNeuralBilinearRGBA(buf, nw, nh, uv + float2( texel.x, 0.0f)).rgb;

    float3 mn = min(c, min(min(n, s), min(w, e)));
    float3 mx = max(c, max(max(n, s), max(w, e)));
    float3 amp = clamp(min(mn, 1.0f - mx) / max(mx, float3(0.001f)), 0.0f, 1.0f);
    float3 weight = sqrt(amp) * (-0.18f * sharpen);
    float3 out = (c + (n + s + w + e) * weight) / (1.0f + 4.0f * weight);
    return clamp(out, 0.0f, 1.0f);
}

/// Depth-disocclusion-aware 3D reprojection: rejects foreground bleed using captured Depth8 in alpha!
inline float3 sampleReprojectedAI(
    device const uchar4* buf,
    uint nw,
    uint nh,
    CameraPose aiCam,
    float3 worldPos,
    float3 rd,
    float worldHitT,
    float halfW,
    float halfH,
    float3 fallbackCol,
    float sharpen,
    thread float& outValid
) {
    float3 dir = (worldHitT > 0.01f) ? (worldPos - aiCam.pos.xyz) : rd;
    float cz = dot(dir, aiCam.forward.xyz);
    if (cz <= 0.05f) {
        outValid = 0.0f;
        return fallbackCol;
    }
    float cx = dot(dir, aiCam.right.xyz) / (cz * halfW);
    float cy = dot(dir, aiCam.up.xyz) / (cz * halfH);
    float2 ruv = float2(cx * 0.5f + 0.5f, 0.5f - cy * 0.5f);

    float edgeX = min(ruv.x, 1.0f - ruv.x);
    float edgeY = min(ruv.y, 1.0f - ruv.y);
    float inside = smoothstep(-0.015f, 0.045f, min(edgeX, edgeY));

    float expectedDepth = (worldHitT > 0.01f)
        ? clamp(1.0f - log(1.0f + length(dir) * 0.12f) / 3.4f, 0.0f, 1.0f)
        : 0.0f;

    float depthDiff = 0.0f;
    float3 aiCol = sampleNeuralDepthGuided(buf, nw, nh, ruv, expectedDepth, depthDiff);
    float depthOk = 1.0f - smoothstep(0.055f, 0.135f, depthDiff);

    float valid = inside * depthOk;
    outValid = valid;
    if (sharpen > 0.01f) aiCol = sharpenNeuralCAS(buf, nw, nh, ruv, aiCol, sharpen);
    return mix(fallbackCol, aiCol, valid);
}

// ---------------------------------------------------------------------------
// Pass 2: Disocclusion-Clean Closed-Loop 3D-Reprojected Conditioning Buffer (1280x704 sRGB + Depth)
// ---------------------------------------------------------------------------
kernel void downsampleCondition(
    texture2d<float, access::sample> colorTex  [[texture(0)]],
    texture2d<float, access::sample> depthNorm [[texture(1)]],
    texture2d<float, access::sample> semTex    [[texture(2)]],
    device uchar4* outCondBuf                  [[buffer(0)]],
    device const uchar4* neuralCurr            [[buffer(1)]],
    constant FrameUniforms& u                  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.neuralW || gid.y >= u.neuralH) return;
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(float(u.neuralW), float(u.neuralH));
    float3 tradRgb  = clamp(colorTex.sample(lin, uv).rgb, 0.0f, 1.0f);
    float depth     = clamp(depthNorm.sample(lin, uv).a, 0.0f, 1.0f);
    float worldHitT = semTex.sample(lin, uv).a;

    // Feed 100% crisp Metal 3D render + exact Depth into ControlNet-Depth (eliminates multi-frame VAE generational blur!)
    uint idx = gid.y * u.neuralW + gid.x;
    outCondBuf[idx] = uchar4(
        uchar(clamp(tradRgb.r, 0.0f, 1.0f) * 255.0f),
        uchar(clamp(tradRgb.g, 0.0f, 1.0f) * 255.0f),
        uchar(clamp(tradRgb.b, 0.0f, 1.0f) * 255.0f),
        uchar(depth * 255.0f)
    );
}

// ---------------------------------------------------------------------------
// Pass 3: 60 FPS Depth-Aware 3D-Reprojected AI Composite + CAS Sharpening + Smooth Crossfade
// ---------------------------------------------------------------------------
kernel void compositeDisplay(
    texture2d<float, access::sample> colorTex  [[texture(0)]],
    texture2d<float, access::sample> depthNorm [[texture(1)]],
    texture2d<float, access::sample> semTex    [[texture(2)]],
    texture2d<float, access::write>  dstTex    [[texture(3)]],
    device const uchar4* neuralCurr            [[buffer(0)]],
    device const uchar4* neuralPrev            [[buffer(1)]],
    constant FrameUniforms& u                  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint dstW = dstTex.get_width();
    uint dstH = dstTex.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;

    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler pnt(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 uv = (float2(gid) + 0.5f) / float2(float(dstW), float(dstH));

    float3 tradCol = colorTex.sample(lin, uv).rgb;
    float4 dn      = depthNorm.sample(lin, uv);
    float3 semCol  = semTex.sample(lin, uv).rgb;
    // Point-sample hit distance: bilinear hitT across silhouettes yields bogus in-between world positions
    float worldHitT = semTex.sample(pnt, uv).a;

    float aspect = float(dstW) / float(dstH);
    float halfH  = tan(u.fov * 0.5f);
    float halfW  = halfH * aspect;
    float ndcX   = uv.x * 2.0f - 1.0f;
    float ndcY   = 1.0f - uv.y * 2.0f;
    float3 rd    = normalize(u.currCam.forward.xyz + u.currCam.right.xyz * (ndcX * halfW) + u.currCam.up.xyz * (ndcY * halfH));
    float3 worldPos = u.currCam.pos.xyz + rd * worldHitT;

    bool showNeural = (u.splitScreen == 1u) ? (uv.x >= 0.5f) : (u.viewMode == 3u);
    float3 neuralCol = tradCol;
    if (!showNeural) {
        // Skip the costly dual-frame reprojection + CAS for pixels that never display it
    } else if (u.neuralReady == 1u) {
        float vCurr = 0.0f;
        float3 currCol = sampleReprojectedAI(
            neuralCurr, u.neuralW, u.neuralH, u.aiCurrCam,
            worldPos, rd, worldHitT, halfW, halfH, tradCol, 0.90f, vCurr
        );
        if (u.hasPrevAi == 1u && u.neuralBlend < 0.999f) {
            float vPrev = 0.0f;
            float3 prevCol = sampleReprojectedAI(
                neuralPrev, u.neuralW, u.neuralH, u.aiPrevCam,
                worldPos, rd, worldHitT, halfW, halfH, currCol, 0.90f, vPrev
            );
            float t = smoothstep(0.0f, 1.0f, clamp(u.neuralBlend, 0.0f, 1.0f));
            neuralCol = mix(prevCol, currCol, t);
        } else {
            neuralCol = currCol;
        }
    } else {
        neuralCol = tradCol * 0.72f + float3(0.04f, 0.05f, 0.09f);
    }

    float3 outCol = tradCol;
    if (u.splitScreen == 1u) {
        float divider = fabs(uv.x - 0.5f) * float(dstW);
        if (divider < 1.5f) {
            outCol = float3(1.0f, 0.88f, 0.55f);
        } else if (uv.x < 0.5f) {
            outCol = tradCol;
        } else {
            outCol = neuralCol;
        }
    } else {
        if (u.viewMode == 0u) {
            outCol = tradCol;
        } else if (u.viewMode == 1u) {
            outCol = float3(dn.a);
        } else if (u.viewMode == 2u) {
            outCol = mix(dn.rgb, semCol, 0.45f);
        } else {
            outCol = neuralCol;
        }
    }

    // Live 60 FPS style-matched atmospheric particles (rain streaks / snowflakes / drifting sakura petals!)
    if (u.splitScreen == 1u || u.viewMode == 0u || u.viewMode == 3u) {
        float2 pUv = uv;
        if (u.styleIdx == 0u) {
            // Subtle glistening diagonal rain streaks in rainy night Kyoto
            float2 rGrid = float2(pUv.x * 160.0f + pUv.y * 18.0f, pUv.y * 22.0f - u.time * 14.0f);
            float2 rCell = floor(rGrid);
            float2 rF = fract(rGrid);
            float rnd = hash12(rCell);
            if (rnd > 0.94f && fabs(rF.x - 0.5f) < 0.08f) {
                float streak = smoothstep(0.0f, 0.25f, rF.y) * (1.0f - smoothstep(0.4f, 1.0f, rF.y));
                outCol += float3(0.55f, 0.65f, 0.85f) * streak * 0.16f;
            }
        } else if (u.styleIdx == 1u) {
            // Gently drifting winter snowflakes
            float2 sGrid = float2(pUv.x * 75.0f + sin(u.time * 0.9f + pUv.y * 4.0f) * 1.4f, pUv.y * 45.0f - u.time * 3.2f);
            float2 sCell = floor(sGrid);
            float2 sF = fract(sGrid) - 0.5f;
            float rnd = hash12(sCell);
            if (rnd > 0.92f) {
                float flake = 1.0f - smoothstep(0.04f, 0.18f, length(sF));
                outCol = mix(outCol, float3(0.96f, 0.98f, 1.0f), flake * 0.55f);
            }
        } else if (u.styleIdx == 2u) {
            // Drifting pink sakura petals at golden sunset
            float2 kGrid = float2(pUv.x * 60.0f - u.time * 2.2f + sin(pUv.y * 6.0f + u.time) * 1.2f, pUv.y * 40.0f - u.time * 2.0f);
            float2 kCell = floor(kGrid);
            float2 kF = fract(kGrid) - 0.5f;
            float rnd = hash12(kCell);
            if (rnd > 0.945f) {
                float petal = 1.0f - smoothstep(0.05f, 0.22f, length(float2(kF.x * 1.4f, kF.y)));
                outCol = mix(outCol, float3(1.0f, 0.74f, 0.82f), petal * 0.65f);
            }
        }
    }

    dstTex.write(float4(clamp(outCol, 0.0f, 1.0f), 1.0f), gid);
}
