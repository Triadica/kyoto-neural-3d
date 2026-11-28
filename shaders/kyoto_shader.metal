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

inline float3 acesFilm(float3 x) {
    float3 num = x * (x * 2.51f + float3(0.03f));
    float3 den = x * (x * 2.43f + float3(0.59f)) + float3(0.14f);
    return clamp(num / den, 0.0f, 1.0f);
}

// ---------------------------------------------------------------------------
// Pass 1: Style-Matched Kyoto 3D G-Buffer Raycaster (sRGB Color + Depth/Normal + World hitT)
// ---------------------------------------------------------------------------
kernel void renderKyotoGBuffer(
    device const GpuBox* boxes                [[buffer(0)]],
    device const GpuTri* tris                 [[buffer(1)]],
    constant FrameUniforms& u                 [[buffer(2)]],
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
    float3 invRd = 1.0f / select(rd, float3(1e-6f), fabs(rd) < 1e-6f);

    Hit best;
    best.t = 240.0f;
    best.normal = float3(0.0f, 1.0f, 0.0f);
    best.albedo = float3(0.0f);
    best.semantic = 0.0f;
    best.emissive = 0.0f;

    // Ground plane (y = 0)
    if (rd.y < -1e-4f) {
        float tG = -ro.y / rd.y;
        if (tG > 0.02f && tG < best.t) {
            float3 hp = ro + rd * tG;
            best.t = tG;
            best.normal = float3(0.0f, 1.0f, 0.0f);
            float2 stoneCell = floor(hp.xz * 2.2f);
            float2 stoneF = fract(hp.xz * 2.2f);
            float grout = (stoneF.x < 0.06f || stoneF.y < 0.06f) ? 0.68f : 1.0f;
            float cobble = (0.86f + 0.14f * hash12(stoneCell)) * grout;
            bool onStreet = fabs(hp.x) < 5.3f;
            best.albedo = onStreet ? float3(0.18f, 0.18f, 0.19f) * cobble : float3(0.24f, 0.25f, 0.22f) * cobble;
            best.semantic = 1.0f;
        }
    }

    for (uint i = 0u; i < u.boxCount; i++) {
        GpuBox b = boxes[i];
        float3 n;
        float2 hit = intersectAABB(ro, invRd, b.minP.xyz, b.maxP.xyz, n);
        if (hit.x > 0.02f && hit.x < best.t) {
            best.t = hit.x;
            best.normal = n;
            best.albedo = b.color.rgb;
            best.semantic = b.minP.w;
            best.emissive = b.color.w;
        }
    }

    for (uint i = 0u; i < u.triCount; i++) {
        GpuTri tr = tris[i];
        float t = intersectTri(ro, rd, tr.v0.xyz, tr.v1.xyz, tr.v2.xyz);
        if (t > 0.02f && t < best.t) {
            best.t = t;
            best.normal = (dot(tr.normal.xyz, rd) < 0.0f) ? tr.normal.xyz : -tr.normal.xyz;
            best.semantic = tr.v0.w;
            best.albedo = (best.semantic > 2.5f) ? float3(0.18f, 0.20f, 0.24f) : float3(0.45f, 0.36f, 0.28f);
            best.emissive = 0.0f;
        }
    }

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
            float slat = 0.72f + 0.28f * smoothstep(0.35f, 0.65f, fract(along * 6.0f));
            baseCol *= slat;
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
            float rib = 0.82f + 0.18f * sin((hp.z + hp.x) * 14.0f);
            baseCol *= rib;
            if (snowFactor > 0.5f && best.normal.y > 0.4f) {
                baseCol = mix(baseCol, float3(0.92f, 0.95f, 1.0f), 0.88f);
            }
        } else if (sem == 4) {
            if (nightFactor > 0.3f && hp.y > 1.5f) {
                float uplight = exp(-fabs(hp.y - 12.0f) * 0.08f) * nightFactor;
                extraGlow += float3(0.95f, 0.56f, 0.24f) * uplight * 0.38f;
            }
        } else if (sem == 1) {
            if (snowFactor > 0.5f) {
                float snowMask = smoothstep(2.6f, 5.2f, fabs(hp.x));
                baseCol = mix(baseCol, float3(0.88f, 0.92f, 0.98f), 0.35f + 0.55f * snowMask);
            }
            if (nightFactor > 0.3f && fabs(hp.x) < 6.0f) {
                float distToLanternRow = fabs(fabs(hp.x) - 4.4f);
                float lanternWave = 0.55f + 0.45f * sin(hp.z * 0.95f);
                float wetPool = exp(-distToLanternRow * 0.65f) * lanternWave * nightFactor;
                float wetNoise = 0.7f + 0.3f * sin(hp.z * 7.0f + hp.x * 5.0f);
                extraGlow += float3(1.0f, 0.50f, 0.16f) * wetPool * wetNoise * 0.42f;
                float centerSpec = exp(-fabs(hp.x) * 0.45f) * smoothstep(-35.0f, 12.0f, hp.z) * nightFactor;
                extraGlow += float3(0.55f, 0.38f, 0.26f) * centerSpec * 0.22f;
            }
        } else if (sem == 5) {
            float wave = 0.5f + 0.5f * sin(hp.z * 1.6f + u.time * 2.2f + hp.x * 0.8f);
            baseCol = mix(baseCol, skyBot * 0.85f, 0.35f + 0.18f * wave);
        }

        if (nightFactor > 0.3f && fabs(hp.x) < 6.5f && hp.y < 5.0f) {
            float bounce = exp(-hp.y * 0.42f) * nightFactor;
            ambient += float3(0.24f, 0.11f, 0.04f) * bounce;
        }

        tradCol = baseCol * (ambient + sunCol * ndl * 0.95f) + extraGlow;

        float fogDensity = (nightFactor > 0.5f) ? 0.0085f : 0.0048f;
        float fog = 1.0f - exp(-best.t * fogDensity);
        tradCol = mix(tradCol, skyBot, clamp(fog, 0.0f, 0.88f));

        normDepth = clamp(1.0f - log(1.0f + best.t * 0.12f) / 3.4f, 0.0f, 1.0f);
        encNormal = best.normal * 0.5f + 0.5f;
    } else {
        tradCol = skyCol;
        normDepth = 0.0f;
        worldHitT = 0.0f;
    }

    float3 srgbCol = pow(acesFilm(tradCol * 1.15f), float3(1.0f / 2.2f));
    colorTex.write(float4(clamp(srgbCol, 0.0f, 1.0f), 1.0f), gid);
    depthNorm.write(float4(encNormal, normDepth), gid);
    semTex.write(float4(semanticColor(best.semantic), worldHitT), gid);
}

// ---------------------------------------------------------------------------
// Pass 2: Downsample 640x384 sRGB + Depth into Apple Silicon Shared Buffer
// ---------------------------------------------------------------------------
kernel void downsampleCondition(
    texture2d<float, access::sample> colorTex  [[texture(0)]],
    texture2d<float, access::sample> depthNorm [[texture(1)]],
    device uchar4* outCondBuf                  [[buffer(0)]],
    constant FrameUniforms& u                  [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.neuralW || gid.y >= u.neuralH) return;
    constexpr sampler lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(float(u.neuralW), float(u.neuralH));
    float3 rgb = clamp(colorTex.sample(lin, uv).rgb, 0.0f, 1.0f);
    float depth = clamp(depthNorm.sample(lin, uv).a, 0.0f, 1.0f);

    uint idx = gid.y * u.neuralW + gid.x;
    outCondBuf[idx] = uchar4(
        uchar(rgb.r * 255.0f),
        uchar(rgb.g * 255.0f),
        uchar(rgb.b * 255.0f),
        uchar(depth * 255.0f)
    );
}

inline float3 sampleNeuralBilinear(device const uchar4* buf, uint nw, uint nh, float2 uv) {
    float2 p = clamp(uv, 0.0f, 1.0f) * float2(float(nw - 1u), float(nh - 1u));
    uint2 p0 = uint2(floor(p));
    uint2 p1 = min(p0 + uint2(1u, 1u), uint2(nw - 1u, nh - 1u));
    float2 f = fract(p);

    float3 c00 = float3(buf[p0.y * nw + p0.x].rgb) / 255.0f;
    float3 c10 = float3(buf[p0.y * nw + p1.x].rgb) / 255.0f;
    float3 c01 = float3(buf[p1.y * nw + p0.x].rgb) / 255.0f;
    float3 c11 = float3(buf[p1.y * nw + p1.x].rgb) / 255.0f;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

/// Reproject current 3D surface point (or infinite sky ray) into an earlier AI camera pose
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
    float3 fallbackCol
) {
    float3 dir = (worldHitT > 0.01f) ? (worldPos - aiCam.pos.xyz) : rd;
    float cz = dot(dir, aiCam.forward.xyz);
    if (cz <= 0.05f) {
        return fallbackCol;
    }
    float cx = dot(dir, aiCam.right.xyz) / (cz * halfW);
    float cy = dot(dir, aiCam.up.xyz) / (cz * halfH);
    float2 ruv = float2(cx * 0.5f + 0.5f, 0.5f - cy * 0.5f);

    // Soft border fade if reprojection reaches outside the captured AI frame frustum
    float edgeX = min(ruv.x, 1.0f - ruv.x);
    float edgeY = min(ruv.y, 1.0f - ruv.y);
    float inside = smoothstep(-0.02f, 0.04f, min(edgeX, edgeY));
    float3 aiCol = sampleNeuralBilinear(buf, nw, nh, ruv);
    return mix(fallbackCol, aiCol, inside);
}

// ---------------------------------------------------------------------------
// Pass 3: 60 FPS 3D-Reprojected AI Composite + Smooth Double-Buffered Crossfade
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
    float2 uv = (float2(gid) + 0.5f) / float2(float(dstW), float(dstH));

    float3 tradCol = colorTex.sample(lin, uv).rgb;
    float4 dn      = depthNorm.sample(lin, uv);
    float4 semVal  = semTex.sample(lin, uv);
    float3 semCol  = semVal.rgb;
    float worldHitT = semVal.a;

    // Reconstruct current ray & 3D world surface point for 60 FPS geometric reprojection
    float aspect = float(dstW) / float(dstH);
    float halfH  = tan(u.fov * 0.5f);
    float halfW  = halfH * aspect;
    float ndcX   = uv.x * 2.0f - 1.0f;
    float ndcY   = 1.0f - uv.y * 2.0f;
    float3 rd    = normalize(u.currCam.forward.xyz + u.currCam.right.xyz * (ndcX * halfW) + u.currCam.up.xyz * (ndcY * halfH));
    float3 worldPos = u.currCam.pos.xyz + rd * worldHitT;

    float3 neuralCol;
    if (u.neuralReady == 1u) {
        float3 currCol = sampleReprojectedAI(
            neuralCurr, u.neuralW, u.neuralH, u.aiCurrCam,
            worldPos, rd, worldHitT, halfW, halfH, tradCol
        );
        if (u.hasPrevAi == 1u && u.neuralBlend < 0.999f) {
            float3 prevCol = sampleReprojectedAI(
                neuralPrev, u.neuralW, u.neuralH, u.aiPrevCam,
                worldPos, rd, worldHitT, halfW, halfH, currCol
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

    dstTex.write(float4(clamp(outCol, 0.0f, 1.0f), 1.0f), gid);
}
