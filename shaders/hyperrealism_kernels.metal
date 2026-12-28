#include <metal_stdlib>
using namespace metal;

struct FrameUniforms {
    uint width;
    uint height;
    float time;
    float duration;
    uint episode;
    uint frameIndex;
    float aspect;
    float pad0;
};

// ============================================================================
// SHARED MATH, NOISE, FBM, PBR (GGX / FRESNEL / ACES) & ATMOSPHERIC UTILITIES
// ============================================================================

inline float hash12(float2 p) {
    float3 p3 = fract(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

inline float hash13(float3 p3) {
    p3 = fract(p3 * 0.1031f);
    p3 += dot(p3, p3.zyx + 31.32f);
    return fract((p3.x + p3.y) * p3.z);
}

inline float2 hash22(float2 p) {
    float3 p3 = fract(float3(p.xyx) * float3(0.1031f, 0.1030f, 0.0973f));
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.xx + p3.yz) * p3.zy);
}

inline float valueNoise2D(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float a = hash12(i + float2(0.0f, 0.0f));
    float b = hash12(i + float2(1.0f, 0.0f));
    float c = hash12(i + float2(0.0f, 1.0f));
    float d = hash12(i + float2(1.0f, 1.0f));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

inline float valueNoise3D(float3 p) {
    float3 i = floor(p);
    float3 f = fract(p);
    float3 u = f * f * (3.0f - 2.0f * f);
    float n000 = hash13(i + float3(0,0,0));
    float n100 = hash13(i + float3(1,0,0));
    float n010 = hash13(i + float3(0,1,0));
    float n110 = hash13(i + float3(1,1,0));
    float n001 = hash13(i + float3(0,0,1));
    float n101 = hash13(i + float3(1,0,1));
    float n011 = hash13(i + float3(0,1,1));
    float n111 = hash13(i + float3(1,1,1));
    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    float nxy0 = mix(nx00, nx10, u.y);
    float nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

inline float2x2 rot2(float a) {
    float c = cos(a), s = sin(a);
    return float2x2(c, -s, s, c);
}

// Eroded ridged multifractal alpine terrain heightfield
inline float fbmAlpine(float2 p, int octaves) {
    float h = 0.0f;
    float amp = 0.56f;
    float freq = 1.0f;
    float weight = 1.0f;
    const float2x2 m = float2x2(0.80f, -0.60f, 0.60f, 0.80f);
    for (int i = 0; i < octaves; i++) {
        float n = valueNoise2D(p * freq);
        float ridge = 1.0f - abs(n * 2.0f - 1.0f);
        ridge = ridge * ridge;
        ridge *= weight;
        weight = clamp(ridge * 1.9f, 0.14f, 1.0f);
        h += ridge * amp;
        p = m * p + float2(1.73f, -2.11f);
        freq *= 2.05f;
        amp *= 0.485f;
    }
    return h;
}

inline float fbm3D(float3 p, int octaves) {
    float v = 0.0f;
    float a = 0.5f;
    for (int i = 0; i < octaves; i++) {
        v += a * valueNoise3D(p);
        p = p * 2.04f + float3(13.1f, -7.4f, 5.7f);
        a *= 0.5f;
    }
    return v;
}

inline float voronoiCaustic(float2 p) {
    float2 ip = floor(p);
    float2 fp = fract(p);
    float d1 = 8.0f, d2 = 8.0f;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 g = float2(float(i), float(j));
            float2 o = hash22(ip + g);
            float2 r = g + o - fp;
            float d = dot(r, r);
            if (d < d1) { d2 = d1; d1 = d; }
            else if (d < d2) { d2 = d; }
        }
    }
    return clamp(1.0f - (sqrt(d2) - sqrt(d1)) * 2.4f, 0.0f, 1.0f);
}

// Cook-Torrance GGX Microfacet BRDF
inline float3 fresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0f - F0) * pow(clamp(1.0f - cosTheta, 0.0f, 1.0f), 5.0f);
}

inline float distributionGGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (NdotH * NdotH * (a2 - 1.0f) + 1.0f);
    return a2 / max(3.14159265f * denom * denom, 1e-5f);
}

inline float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0f;
    float k = (r * r) / 8.0f;
    return NdotV / max(NdotV * (1.0f - k) + k, 1e-5f);
}

inline float3 evaluatePBR(float3 N, float3 V, float3 L, float3 albedo, float roughness, float metallic, float3 radiance) {
    float3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 0.0f);
    float NdotV = max(dot(N, V), 1e-4f);
    float NdotH = max(dot(N, H), 0.0f);
    float HdotV = max(dot(H, V), 0.0f);

    float3 F0 = mix(float3(0.04f), albedo, metallic);
    float3 F = fresnelSchlick(HdotV, F0);
    float D = distributionGGX(NdotH, max(roughness, 0.035f));
    float G = geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);

    float3 spec = (D * G * F) / max(4.0f * NdotV * NdotL, 1e-4f);
    float3 kD = (1.0f - F) * (1.0f - metallic);
    return (kD * albedo / 3.14159265f + spec) * radiance * NdotL;
}

// High-contrast Rayleigh + Mie cinematic sky
inline float3 evaluateSky(float3 rd, float3 sunDir, float3 sunCol, float3 horizonTint) {
    float sunAmt = max(dot(rd, sunDir), 0.0f);
    float elev = max(rd.y, 0.0f);

    float3 zenith = float3(0.028f, 0.095f, 0.28f);
    float3 midSky = float3(0.11f, 0.26f, 0.50f);
    float3 sky = mix(horizonTint, midSky, smoothstep(0.0f, 0.28f, elev));
    sky = mix(sky, zenith, smoothstep(0.18f, 0.72f, elev));

    // Mie forward scattering aureole + crisp solar disk
    float mie = pow(sunAmt, 10.0f) * 0.42f + pow(sunAmt, 90.0f) * 1.45f;
    float sunDisk = smoothstep(0.99935f, 0.99982f, sunAmt) * 14.0f;
    sky += sunCol * (mie + sunDisk);

    float hBand = exp(-abs(rd.y) * 13.0f);
    sky += horizonTint * hBand * (0.22f + 0.52f * pow(sunAmt, 4.0f));
    return sky;
}

inline float3x3 setCamera(float3 ro, float3 ta, float roll) {
    float3 cw = normalize(ta - ro);
    float3 cp = float3(sin(roll), cos(roll), 0.0f);
    float3 cu = normalize(cross(cw, cp));
    float3 cv = cross(cu, cw);
    return float3x3(cu, cv, cw);
}

// ============================================================================
// EPISODE 47: ALPINE FJORD HYPERREALISM + ADAPTIVE QUADTREE vs CBT vs CDLOD vs NANITE
// ============================================================================

inline float alpineTerrainH(float2 p, int octaves) {
    float valleyCenter = sin(p.y * 0.11f) * 3.8f + cos(p.y * 0.055f) * 1.4f;
    float distFromValley = abs(p.x - valleyCenter);
    // Wider clean fjord channel so foreground ridges frame dramatically without camera clip
    float fjordMask = smoothstep(2.45f, 9.8f, distFromValley);

    float baseMtn = fbmAlpine(p * 0.088f + float2(1.9f, 0.4f), octaves);
    float h = baseMtn * (6.2f * fjordMask + 0.24f);

    // Scenic rocky shore ledges along fjord banks
    float shore = exp(-pow(distFromValley - 3.35f, 2.0f) * 0.85f) *
                  smoothstep(-0.15f, 0.75f, sin(p.y * 0.22f + 1.1f));
    h += shore * (0.48f + 0.58f * fbmAlpine(p * 0.28f, max(octaves - 3, 3)));

    float subWater = (1.0f - fjordMask) * 0.55f;
    return h - subWater;
}

inline float3 alpineNormal(float2 p, float eps) {
    float hL = alpineTerrainH(p - float2(eps, 0.0f), 8);
    float hR = alpineTerrainH(p + float2(eps, 0.0f), 8);
    float hD = alpineTerrainH(p - float2(0.0f, eps), 8);
    float hU = alpineTerrainH(p + float2(0.0f, eps), 8);
    return normalize(float3(hL - hR, 2.0f * eps, hD - hU));
}

inline float alpineCurvature(float2 p, float stepSize) {
    float hc = alpineTerrainH(p, 5);
    float hx = alpineTerrainH(p + float2(stepSize, 0.0f), 5) + alpineTerrainH(p - float2(stepSize, 0.0f), 5);
    float hz = alpineTerrainH(p + float2(0.0f, stepSize), 5) + alpineTerrainH(p - float2(0.0f, stepSize), 5);
    return abs(0.25f * (hx + hz) - hc);
}

inline float3 paletteThermal(float t) {
    float3 a = float3(0.06f, 0.20f, 0.55f);
    float3 b = float3(0.02f, 0.78f, 0.90f);
    float3 c = float3(0.08f, 0.92f, 0.52f);
    float3 d = float3(0.98f, 0.68f, 0.10f);
    float3 e = float3(1.00f, 0.24f, 0.34f);
    t = clamp(t, 0.0f, 1.0f);
    if (t < 0.25f) return mix(a, b, t * 4.0f);
    if (t < 0.50f) return mix(b, c, (t - 0.25f) * 4.0f);
    if (t < 0.75f) return mix(c, d, (t - 0.50f) * 4.0f);
    return mix(d, e, (t - 0.75f) * 4.0f);
}

// High-density, razor-sharp competitive LOD architecture overlays!
inline float3 evaluateArchitectureOverlay(int mode, float3 hitPos, float3 camPos, float dist, float3 baseCol, float time) {
    float2 xz = hitPos.xz;
    // mode 0: Recursively Adaptive Quadtree (2:1 Balanced RAQ) — dense 6-level curvature-driven hierarchy!
    if (mode == 0) {
        float curv = alpineCurvature(xz, 0.28f);
        float errorMetric = (36.0f + curv * 135.0f) / max(dist, 0.8f);
        float levelF = clamp(floor(log2(max(errorMetric, 1.0f))), 0.0f, 6.0f);
        float cellSize = 4.4f / exp2(levelF);
        float2 cellUV = fract(xz / cellSize);
        float2 edgeD = min(cellUV, 1.0f - cellUV) * cellSize;
        float lineW = max(0.011f, dist * 0.0036f);
        float gridLine = 1.0f - smoothstep(lineW * 0.35f, lineW * 1.25f, min(edgeD.x, edgeD.y));
        // Show parent 2x boundary subtly to visualize nested recursive splits
        float2 parUV = fract(xz / (cellSize * 2.0f));
        float2 parD = min(parUV, 1.0f - parUV) * (cellSize * 2.0f);
        float parLine = 1.0f - smoothstep(lineW * 0.55f, lineW * 1.6f, min(parD.x, parD.y));

        float3 levelCol = paletteThermal(levelF / 6.0f);
        float3 tinted = mix(baseCol * 0.55f, baseCol * 0.42f + levelCol * 0.26f, 0.52f);
        float pulse = 0.88f + 0.12f * sin(time * 3.8f - dist * 0.45f);
        return tinted + (levelCol * 1.55f * gridLine + float3(0.25f, 1.0f, 0.82f) * 0.65f * parLine) * pulse;
    }
    // mode 1: Dupuy Concurrent Binary Tree (CBT-LEB Longest-Edge Triangle Bisection) — dense right-isosceles triangle lattice!
    if (mode == 1) {
        float curv = alpineCurvature(xz, 0.28f);
        float errorMetric = (44.0f + curv * 165.0f) / max(dist, 0.8f);
        float levelF = clamp(floor(log2(max(errorMetric, 1.0f))), 0.0f, 7.0f);
        float cellSize = 4.6f / exp2(floor(levelF * 0.5f));
        float2 uv = fract(xz / cellSize);
        float dAxis = min(min(uv.x, 1.0f - uv.x), min(uv.y, 1.0f - uv.y));
        float dDiag1 = abs(uv.x - uv.y) * 0.7071f;
        float dDiag2 = abs(uv.x + uv.y - 1.0f) * 0.7071f;
        float parity = fmod(levelF, 2.0f);
        float dTri = min(dAxis, parity > 0.5f ? min(dDiag1, dDiag2) : dDiag1) * cellSize;

        float lineW = max(0.010f, dist * 0.0034f);
        float triLine = 1.0f - smoothstep(lineW * 0.35f, lineW * 1.2f, dTri);
        float3 cbtCol = mix(float3(0.10f, 0.80f, 1.0f), float3(0.84f, 0.45f, 1.0f), levelF / 7.0f);
        return baseCol * 0.52f + cbtCol * 0.12f + cbtCol * 1.75f * triLine;
    }
    // mode 2: CDLOD / Geometry Clipmaps (Camera-Centered Geomorphing Concentric Rings)
    if (mode == 2) {
        float radialD = length(xz - camPos.xz);
        float ringF = log2(max(radialD * 0.38f, 1.0f));
        float ringIdx = floor(ringF);
        float ringFrac = fract(ringF);
        float cellSize = 0.22f * exp2(ringIdx);
        float2 uv = fract(xz / cellSize);
        float2 edgeD = min(uv, 1.0f - uv) * cellSize;
        float lineW = max(0.010f, dist * 0.0034f);
        float gridLine = 1.0f - smoothstep(lineW * 0.35f, lineW * 1.2f, min(edgeD.x, edgeD.y));
        float morphBand = smoothstep(0.86f, 0.98f, ringFrac) + (1.0f - smoothstep(0.0f, 0.07f, ringFrac));
        float3 ringCol = mix(float3(1.0f, 0.65f, 0.12f), float3(0.12f, 0.95f, 0.72f), fract(ringIdx * 0.31f));
        return baseCol * 0.52f + ringCol * (gridLine * 1.45f + morphBand * 0.55f);
    }
    // mode 3: Unreal Nanite Micro-Polygon Meshlet Cluster DAG
    float scale = max(0.085f, dist * 0.028f);
    float2 p = xz / scale;
    float2 ip = floor(p);
    float2 fp = fract(p);
    float md = 8.0f;
    float2 bestId = ip;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 g = float2(float(i), float(j));
            float2 o = hash22(ip + g);
            float2 r = g + o - fp;
            float d = dot(r, r);
            if (d < md) { md = d; bestId = ip + g; }
        }
    }
    float3 clusterCol = 0.32f + 0.68f * cos(6.28318f * (hash12(bestId) + float3(0.0f, 0.33f, 0.67f)));
    float lum = clamp(dot(baseCol, float3(0.3f, 0.55f, 0.15f)) * 1.6f + 0.28f, 0.25f, 1.35f);
    return mix(baseCol * 0.35f, clusterCol * lum, 0.68f);
}

inline float volumetricCloudLayer(float3 ro, float3 rd, float3 sunDir, float time, thread float3 &cloudLight) {
    if (rd.y <= 0.015f) { cloudLight = float3(0.0f); return 0.0f; }
    float t0 = (13.0f - ro.y) / rd.y;
    float t1 = (20.5f - ro.y) / rd.y;
    if (t0 < 0.0f || t0 > 240.0f) { cloudLight = float3(0.0f); return 0.0f; }
    t1 = min(t1, t0 + 52.0f);

    float trans = 1.0f;
    float3 accum = float3(0.0f);
    const int STEPS = 14;
    float dt = (t1 - t0) / float(STEPS);
    float cosTheta = dot(rd, sunDir);
    float g = 0.72f;
    float hg = (1.0f - g * g) / (4.0f * 3.14159f * pow(max(1.0f + g * g - 2.0f * g * cosTheta, 0.05f), 1.5f));
    float phase = mix(0.25f, hg * 2.3f, 0.65f);

    for (int i = 0; i < STEPS; i++) {
        float t = t0 + (float(i) + 0.5f) * dt;
        float3 p = ro + rd * t;
        float hFrac = clamp((p.y - 13.0f) / 7.5f, 0.0f, 1.0f);
        float hShape = smoothstep(0.0f, 0.24f, hFrac) * (1.0f - smoothstep(0.55f, 1.0f, hFrac));
        float3 cp = p * float3(0.024f, 0.058f, 0.024f) + float3(time * 0.02f, 0.0f, time * 0.014f);
        float n = fbm3D(cp, 4);
        float dens = max(0.0f, (n - 0.50f) * 2.8f) * hShape;
        if (dens > 0.002f) {
            float3 sp = (p + sunDir * 2.8f) * float3(0.024f, 0.058f, 0.024f) + float3(time * 0.02f, 0.0f, time * 0.014f);
            float sDens = max(0.0f, (fbm3D(sp, 3) - 0.48f) * 2.8f);
            float beer = exp(-sDens * 3.1f);
            float powder = 1.0f - exp(-dens * 4.0f);
            float3 directL = float3(2.25f, 1.48f, 0.94f) * beer * mix(0.45f, 1.55f, powder) * (0.45f + phase);
            float3 ambL = mix(float3(0.10f, 0.18f, 0.34f), float3(0.76f, 0.50f, 0.38f), hFrac) * 0.52f;
            float alpha = 1.0f - exp(-dens * dt * 0.26f);
            accum += trans * (directL + ambL) * alpha;
            trans *= (1.0f - alpha);
            if (trans < 0.03f) break;
        }
    }
    cloudLight = accum;
    return 1.0f - trans;
}

inline float3 renderAlpineRay(float3 ro, float3 rd, float3 sunDir, float time, int overlayMode, float laserSweepX, float2 screenUV) {
    float3 sunCol = float3(2.65f, 1.62f, 0.96f);
    float3 horizonCol = float3(0.86f, 0.50f, 0.32f);
    float waterY = 0.38f;

    float t = 0.25f;
    float tMax = 118.0f;
    bool hitTerrain = false;
    float prevT = t;
    for (int i = 0; i < 128; i++) {
        float3 p = ro + rd * t;
        float h = alpineTerrainH(p.xz, 6);
        float d = p.y - h;
        if (d < 0.0022f * t) {
            float a = prevT, b = t;
            for (int r = 0; r < 5; r++) {
                float mid = 0.5f * (a + b);
                float3 mp = ro + rd * mid;
                if (mp.y - alpineTerrainH(mp.xz, 8) < 0.0f) b = mid; else a = mid;
            }
            t = 0.5f * (a + b);
            hitTerrain = true;
            break;
        }
        prevT = t;
        t += max(0.045f, d * 0.42f + t * 0.0055f);
        if (t > tMax) break;
    }

    float tWater = (waterY - ro.y) / rd.y;
    bool hitWater = (rd.y < -0.0005f) && (tWater > 0.1f) && (tWater < tMax) && (!hitTerrain || tWater < t);

    float3 col = evaluateSky(rd, sunDir, sunCol, horizonCol);

    if (!hitTerrain && !hitWater) {
        float3 cl = float3(0.0f);
        float ca = volumetricCloudLayer(ro, rd, sunDir, time, cl);
        col = col * (1.0f - ca) + cl;
        return col;
    }

    if (hitWater) {
        float3 wp = ro + rd * tWater;
        float2 uv1 = wp.xz * 1.55f + float2(time * 0.38f, -time * 0.24f);
        float2 uv2 = wp.xz * 4.10f + float2(-time * 0.54f, time * 0.44f);
        float w0 = valueNoise2D(uv1) * 0.65f + valueNoise2D(uv2) * 0.35f;
        float wx = valueNoise2D(uv1 + float2(0.05f, 0.0f)) * 0.65f + valueNoise2D(uv2 + float2(0.05f, 0.0f)) * 0.35f;
        float wz = valueNoise2D(uv1 + float2(0.0f, 0.05f)) * 0.65f + valueNoise2D(uv2 + float2(0.0f, 0.05f)) * 0.35f;
        float3 wN = normalize(float3((w0 - wx) * 0.42f, 1.0f, (w0 - wz) * 0.42f));

        float cosTheta = max(dot(-rd, wN), 0.0f);
        float F = 0.02f + 0.98f * pow(1.0f - cosTheta, 5.0f);

        float3 reflDir = reflect(rd, wN);
        reflDir.y = max(reflDir.y, 0.01f);
        float3 reflCol = evaluateSky(reflDir, sunDir, sunCol, horizonCol);
        float rt = 0.5f;
        for (int i = 0; i < 42; i++) {
            float3 rp = wp + reflDir * rt;
            float rh = alpineTerrainH(rp.xz, 5);
            if (rp.y < rh) {
                float3 rN = alpineNormal(rp.xz, 0.05f);
                float rDiff = max(dot(rN, sunDir), 0.0f);
                float snowM = smoothstep(1.30f, 2.25f, rp.y) * smoothstep(0.42f, 0.82f, rN.y);
                float3 rAlb = mix(float3(0.07f, 0.08f, 0.10f), float3(0.88f, 0.92f, 0.98f), snowM);
                reflCol = rAlb * (sunCol * rDiff * 1.15f + float3(0.16f, 0.28f, 0.48f) * 0.42f);
                float rFog = 1.0f - exp(-rt * 0.013f);
                reflCol = mix(reflCol, horizonCol * 0.72f, rFog);
                break;
            }
            rt += max(0.22f, (rp.y - rh) * 0.65f + rt * 0.028f);
            if (rt > 65.0f) break;
        }
        float bedH = alpineTerrainH(wp.xz, 5);
        float waterDepth = max(0.0f, waterY - bedH);
        float3 deepCol = float3(0.008f, 0.048f, 0.088f);
        float3 shallowCol = float3(0.035f, 0.19f, 0.23f);
        float3 refrCol = mix(shallowCol, deepCol, 1.0f - exp(-waterDepth * 3.2f));
        float foam = smoothstep(0.09f, 0.005f, waterDepth) * (0.45f + 0.55f * valueNoise2D(wp.xz * 9.5f + time));
        refrCol = mix(refrCol, float3(0.86f, 0.93f, 0.97f), foam * 0.65f);

        float3 H = normalize(-rd + sunDir);
        float glitter = pow(max(dot(wN, H), 0.0f), 480.0f) * 7.5f;
        col = mix(refrCol, reflCol, clamp(F * 1.15f, 0.08f, 0.96f)) + sunCol * glitter;

        float fogF = 1.0f - exp(-tWater * 0.0092f);
        float sunGlow = pow(max(dot(rd, sunDir), 0.0f), 6.0f);
        float3 fogCol = mix(float3(0.20f, 0.34f, 0.54f), horizonCol * 1.05f, 0.48f + 0.52f * sunGlow);
        col = mix(col, fogCol, fogF);

        if (overlayMode >= 0 && screenUV.x < laserSweepX) {
            col = evaluateArchitectureOverlay(overlayMode, wp, ro, tWater, col, time);
        }
        return col;
    }

    float3 hp = ro + rd * t;
    float eps = max(0.007f, t * 0.0019f);
    float3 N = alpineNormal(hp.xz, eps);
    float mNoise = valueNoise2D(hp.xz * 22.0f);
    float mNoiseX = valueNoise2D(hp.xz * 22.0f + float2(0.07f, 0.0f));
    float mNoiseZ = valueNoise2D(hp.xz * 22.0f + float2(0.0f, 0.07f));
    N = normalize(N + float3(mNoise - mNoiseX, 0.0f, mNoise - mNoiseZ) * 0.34f);

    float shadow = 1.0f;
    float st = 0.08f;
    for (int i = 0; i < 38; i++) {
        float3 sp = hp + sunDir * st;
        float sh = alpineTerrainH(sp.xz, 5);
        float sd = sp.y - sh;
        shadow = min(shadow, clamp(7.5f * sd / st, 0.0f, 1.0f));
        if (shadow < 0.01f) break;
        st += clamp(sd * 0.65f, 0.08f, 1.8f);
        if (st > 35.0f) break;
    }

    float hLocal = alpineTerrainH(hp.xz, 6);
    float hAvg = 0.25f * (alpineTerrainH(hp.xz + float2(0.32f, 0.0f), 5) +
                          alpineTerrainH(hp.xz - float2(0.32f, 0.0f), 5) +
                          alpineTerrainH(hp.xz + float2(0.0f, 0.32f), 5) +
                          alpineTerrainH(hp.xz - float2(0.0f, 0.32f), 5));
    float ao = clamp(0.62f + (hLocal - hAvg) * 1.6f, 0.18f, 1.0f);

    float strata = 0.5f + 0.5f * sin(hp.y * 10.5f + fbmAlpine(hp.xz * 0.9f, 3) * 5.2f);
    float3 rockAlbedo = mix(float3(0.055f, 0.062f, 0.075f), float3(0.18f, 0.16f, 0.145f), strata);
    float mossMask = smoothstep(0.52f, 1.25f, hp.y) * (1.0f - smoothstep(1.55f, 2.25f, hp.y)) * smoothstep(0.60f, 0.85f, N.y);
    float3 mossAlbedo = float3(0.045f, 0.11f, 0.048f);
    float snowMask = smoothstep(1.22f + 0.32f * mNoise, 2.15f, hp.y) * smoothstep(0.40f, 0.74f, N.y);
    float3 snowAlbedo = float3(0.90f, 0.94f, 0.99f);
    float wetMask = 1.0f - smoothstep(waterY, waterY + 0.28f, hp.y);

    float3 albedo = mix(rockAlbedo, mossAlbedo, mossMask * 0.82f);
    albedo = mix(albedo, snowAlbedo, snowMask);
    albedo *= mix(1.0f, 0.38f, wetMask);

    float roughness = mix(0.74f, 0.34f, snowMask);
    roughness = mix(roughness, 0.12f, wetMask);

    float3 V = -rd;
    float3 direct = evaluatePBR(N, V, sunDir, albedo, roughness, 0.0f, sunCol * 2.45f) * shadow;
    float3 skyAmb = albedo * mix(float3(0.08f, 0.15f, 0.28f), float3(0.24f, 0.38f, 0.68f), 0.5f + 0.5f * N.y) * 0.46f * ao;
    float3 bounceGI = albedo * horizonCol * 0.22f * clamp(0.5f - 0.5f * N.y + 0.4f * max(dot(N, -sunDir), 0.0f), 0.0f, 1.0f) * ao;
    float snowSparkle = snowMask * pow(hash12(floor(hp.xz * 56.0f)), 26.0f) * shadow * 2.4f;

    col = direct + skyAmb + bounceGI + float3(1.0f, 0.97f, 0.92f) * snowSparkle;

    // Crisp alpine aerial perspective (clearer foreground, glowing golden distant ridges)
    float heightFog = exp(-max(hp.y - 0.35f, 0.0f) * 0.62f) * (1.0f - exp(-t * 0.018f));
    float distFog = 1.0f - exp(-t * 0.0088f);
    float sunGlow = pow(max(dot(rd, sunDir), 0.0f), 6.0f);
    float3 fogCol = mix(float3(0.18f, 0.31f, 0.52f), horizonCol * 1.15f, 0.42f + 0.58f * sunGlow);
    col = mix(col, fogCol, clamp(distFog + heightFog * 0.38f, 0.0f, 0.90f));

    if (overlayMode >= 0 && screenUV.x < laserSweepX) {
        col = evaluateArchitectureOverlay(overlayMode, hp, ro, t, col, time);
    }
    if (overlayMode >= 0 && laserSweepX > 0.005f && laserSweepX < 0.995f) {
        float scanD = abs(screenUV.x - laserSweepX);
        col += float3(0.12f, 0.98f, 0.82f) * exp(-scanD * 240.0f) * 2.4f;
    }
    return col;
}

kernel void ep47_alpine_quadtree_cbt_nanite(
    texture2d<float, access::write> outHDR [[texture(0)]],
    constant FrameUniforms &u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
    float t = u.time;

    float camZ = t * 1.45f;
    float camX = sin(camZ * 0.11f) * 3.5f + cos(t * 0.25f) * 0.55f;
    float camY = 3.15f + sin(t * 0.22f) * 0.32f;
    float3 ro = float3(camX, camY, camZ);
    float lookZ = camZ + 8.5f;
    float lookX = sin(lookZ * 0.11f) * 3.8f;
    float3 ta = float3(lookX, 1.38f + sin(t * 0.18f) * 0.15f, lookZ);
    float3x3 cam = setCamera(ro, ta, sin(t * 0.25f) * 0.028f);

    float3 sunDir = normalize(float3(0.58f, 0.21f + 0.02f * sin(t * 0.15f), 0.78f));

    int overlayMode = -1;
    float laserX = 0.0f;
    float2 sampleUV = uv;
    bool isQuadGrid = (t >= 7.8f && t < 12.6f);
    float borderMask = 0.0f;

    if (t >= 3.6f && t < 7.8f) {
        overlayMode = 0;
        laserX = smoothstep(3.6f, 5.2f, t);
    } else if (isQuadGrid) {
        float2 q = uv * 2.0f;
        int qx = (q.x >= 1.0f) ? 1 : 0;
        int qy = (q.y >= 1.0f) ? 1 : 0;
        overlayMode = qy * 2 + qx;
        sampleUV = fract(q);
        laserX = 1.5f;
        float bx = abs(uv.x - 0.5f) * float(u.width);
        float by = abs(uv.y - 0.5f) * float(u.height);
        if (bx < 1.5f || by < 1.5f) borderMask = 1.0f;
    } else if (t >= 12.6f && t < 14.0f) {
        overlayMode = 3;
        laserX = 1.0f - smoothstep(12.6f, 13.8f, t);
    }

    float2 p = (sampleUV * 2.0f - 1.0f);
    p.y = -p.y;
    p.x *= u.aspect;
    float3 rd = normalize(cam * float3(p, 1.75f));

    float3 col = renderAlpineRay(ro, rd, sunDir, t, overlayMode, laserX, sampleUV);
    if (borderMask > 0.5f) {
        col = float3(0.15f, 0.90f, 0.98f) * 1.6f;
    }
    outHDR.write(float4(max(col, float3(0.0f)), 1.0f), gid);
}

// ============================================================================
// EPISODE 48: SVDAG MENGER MONOLITH + CHROMATIC CRYSTAL + 3DGRT GAUSSIAN ORB + RADIANCE CASCADES GI
// ============================================================================

inline float sdBox(float3 p, float3 b) {
    float3 q = abs(p) - b;
    return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f);
}

inline float sdTorus(float3 p, float2 t) {
    float2 q = float2(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

inline float sdMengerSVDAG(float3 p, float size) {
    float d = sdBox(p, float3(size));
    float s = 1.0f;
    for (int m = 0; m < 4; m++) {
        float3 a = fmod(abs(p * s / size + 1.0f), 2.0f) - 1.0f;
        s *= 3.0f;
        float3 r = abs(1.0f - 3.0f * abs(a));
        float da = max(r.x, r.y);
        float db = max(r.y, r.z);
        float dc = max(r.z, r.x);
        float c = (min(da, min(db, dc)) - 1.0f) * size / s;
        d = max(d, c);
    }
    return d;
}

inline float2 mapSanctuary(float3 p, float time, bool includeGlass) {
    float2 res = float2(p.y, 1.0f); // Wet dark basalt mirror floor

    // 1. Floating SVDAG Menger Monolith
    float3 mp = p - float3(-1.38f, 1.50f + 0.08f * sin(time * 0.9f), 0.0f);
    mp.xz = rot2(time * 0.25f) * mp.xz;
    mp.xy = rot2(0.28f * sin(time * 0.18f)) * mp.xy;
    float dSVDAG = sdMengerSVDAG(mp, 0.88f);
    if (dSVDAG < res.x) res = float2(dSVDAG, 2.0f);

    // 2. Brushed Gold Gimbal + Architectural Colonnade + Ceiling Rib Arch
    float3 gp = p - float3(1.42f, 1.44f, -0.15f);
    float3 g1 = gp; g1.xz = rot2(time * 0.45f) * g1.xz; g1.xy = rot2(0.55f) * g1.xy;
    float3 g2 = gp; g2.yz = rot2(-time * 0.38f) * g2.yz;
    float dGimbal = min(sdTorus(g1, float2(0.88f, 0.042f)), sdTorus(g2, float2(0.75f, 0.030f)));
    float3 cp = p;
    cp.x = fmod(cp.x + 12.0f, 3.0f) - 1.5f;
    cp.z = p.z - (-4.2f);
    float dCols = sdBox(cp - float3(0.0f, 2.8f, 0.0f), float3(0.26f, 2.8f, 0.26f));
    float dLintel = sdBox(p - float3(0.0f, 4.45f, -4.2f), float3(14.0f, 0.35f, 0.45f));
    float dPlinth1 = sdBox(p - float3(-1.38f, 0.11f, 0.0f), float3(1.15f, 0.11f, 1.15f)) - 0.02f;
    float dPlinth2 = sdBox(p - float3(1.42f, 0.11f, -0.15f), float3(1.05f, 0.11f, 1.05f)) - 0.02f;
    float dGold = min(dGimbal, min(min(dCols, dLintel), min(dPlinth1, dPlinth2)));
    if (dGold < res.x) res = float2(dGold, 3.0f);

    // 3. Dynamic Emissive Area Light Bars (Warm Amber & Cool Cyan)
    float barShift = sin(time * 0.65f) * 0.72f;
    float dAmberBar = sdBox(p - float3(-2.85f, 1.78f + barShift * 0.35f, -1.55f), float3(0.065f, 1.38f, 0.065f)) - 0.02f;
    if (dAmberBar < res.x) res = float2(dAmberBar, 4.0f);

    float dCyanBar = sdBox(p - float3(2.85f, 1.78f - barShift * 0.35f, -1.55f), float3(0.065f, 1.38f, 0.065f)) - 0.02f;
    if (dCyanBar < res.x) res = float2(dCyanBar, 5.0f);

    // 4. Foreground Physically Refractive Crystal Sphere
    if (includeGlass) {
        float3 sp = p - float3(0.05f, 0.68f, 1.32f);
        float dGlass = length(sp) - 0.56f;
        if (dGlass < res.x) res = float2(dGlass, 6.0f);
    }
    return res;
}

inline float3 calcSanctuaryNormal(float3 p, float time, bool includeGlass) {
    const float e = 0.0018f;
    float2 h = float2(1.0f, -1.0f) * 0.5773f * e;
    return normalize(
        h.xyy * mapSanctuary(p + h.xyy, time, includeGlass).x +
        h.yyx * mapSanctuary(p + h.yyx, time, includeGlass).x +
        h.yxy * mapSanctuary(p + h.yxy, time, includeGlass).x +
        h.xxx * mapSanctuary(p + h.xxx, time, includeGlass).x
    );
}

// Crisp Ray-Traced 3DGRT Anisotropic Gaussian Constellation (32 tight glowing ellipsoids!)
inline float4 trace3DGRTGaussians(float3 ro, float3 rd, float tMax, float time) {
    float3 center = float3(1.42f, 1.44f, -0.15f);
    float3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - 0.72f * 0.72f;
    float disc = b * b - c;
    if (disc < 0.0f) return float4(0.0f);
    float t0 = max(0.01f, -b - sqrt(disc));
    float t1 = min(tMax, -b + sqrt(disc));
    if (t1 <= t0) return float4(0.0f);

    float3 accum = float3(0.0f);
    float alpha = 0.0f;

    for (int i = 0; i < 32; i++) {
        float fi = float(i);
        float a1 = fi * 2.39996f + time * (0.48f + 0.025f * fi);
        float lat = (fi / 31.0f) * 2.0f - 1.0f;
        float ringR = sqrt(max(1.0f - lat * lat, 0.04f)) * (0.24f + 0.34f * fract(fi * 0.618f));
        float3 gPos = center + float3(cos(a1) * ringR, lat * 0.44f + 0.06f * sin(time + fi), sin(a1) * ringR);

        float tHit = dot(gPos - ro, rd);
        if (tHit < t0 || tHit > t1) continue;
        float3 dVec = (ro + rd * tHit) - gPos;
        float3 tang = normalize(float3(-sin(a1), 0.25f * cos(a1), cos(a1)));
        float para = dot(dVec, tang);
        float3 perp = dVec - tang * para;
        float sigmaPara = 0.135f;
        float sigmaPerp = 0.040f;
        float mahal2 = (para * para) / (sigmaPara * sigmaPara) + dot(perp, perp) / (sigmaPerp * sigmaPerp);
        float resp = exp(-0.5f * mahal2);
        if (resp > 0.02f) {
            float3 gCol = mix(float3(0.06f, 0.90f, 1.0f), float3(1.0f, 0.36f, 0.72f), fract(fi * 0.29f));
            gCol = mix(gCol, float3(1.0f, 0.78f, 0.22f), 0.35f * smoothstep(-0.3f, 0.8f, sin(fi * 1.7f + time)));
            float w = resp * 0.55f;
            accum += (1.0f - alpha) * gCol * w * 2.3f;
            alpha = clamp(alpha + (1.0f - alpha) * w * 0.58f, 0.0f, 0.96f);
        }
    }
    return float4(accum, alpha);
}

inline float calcSoftShadowSanctuary(float3 ro, float3 rd, float mint, float maxt, float time) {
    float res = 1.0f;
    float t = mint;
    for (int i = 0; i < 32; i++) {
        float h = mapSanctuary(ro + rd * t, time, false).x;
        res = min(res, clamp(12.0f * h / t, 0.0f, 1.0f));
        if (res < 0.005f || t > maxt) break;
        t += clamp(h, 0.02f, 0.32f);
    }
    return clamp(res, 0.0f, 1.0f);
}

inline float calcAOSanctuary(float3 pos, float3 nor, float time) {
    float occ = 0.0f;
    float sca = 1.0f;
    for (int i = 0; i < 5; i++) {
        float h = 0.025f + 0.14f * float(i);
        float d = mapSanctuary(pos + h * nor, time, false).x;
        occ += (h - d) * sca;
        sca *= 0.72f;
    }
    return clamp(1.0f - 2.8f * occ, 0.06f, 1.0f);
}

inline float3 shadeSanctuarySurface(float3 p, float3 N, float3 V, float matID, float time, bool enableMultiBounceGI) {
    float barShift = sin(time * 0.65f) * 0.72f;
    float3 amberPos = float3(-2.85f, 1.78f + barShift * 0.35f, -1.55f);
    float3 cyanPos  = float3(2.85f, 1.78f - barShift * 0.35f, -1.55f);
    float3 amberRad = float3(1.0f, 0.52f, 0.14f) * 16.0f;
    float3 cyanRad  = float3(0.10f, 0.84f, 1.0f) * 16.0f;
    float3 keyDir   = normalize(float3(0.32f, 0.80f, 0.50f));

    if (matID == 4.0f) return float3(4.5f, 1.95f, 0.45f);
    if (matID == 5.0f) return float3(0.35f, 2.95f, 4.5f);

    float3 albedo = float3(0.06f);
    float roughness = 0.22f;
    float metallic = 0.0f;

    if (matID == 1.0f) {
        float2 tile = abs(fract(p.xz * 0.75f) - 0.5f);
        float grout = smoothstep(0.472f, 0.495f, max(tile.x, tile.y));
        float puddle = smoothstep(0.42f, 0.62f, valueNoise2D(p.xz * 0.65f + float2(1.2f, 3.4f)));
        float micro = valueNoise2D(p.xz * 14.0f);
        albedo = mix(float3(0.022f, 0.025f, 0.032f), float3(0.052f, 0.056f, 0.064f), micro) * (1.0f - 0.62f * grout);
        roughness = mix(0.32f, 0.045f, puddle);
        metallic = 0.05f;
    } else if (matID == 2.0f) {
        float aoEdge = calcAOSanctuary(p, N, time);
        float edgeWear = smoothstep(0.68f, 0.94f, aoEdge);
        albedo = mix(float3(0.035f, 0.040f, 0.052f), float3(0.95f, 0.74f, 0.28f), edgeWear * 0.65f);
        roughness = mix(0.24f, 0.14f, edgeWear);
        metallic = mix(0.42f, 0.95f, edgeWear);
    } else if (matID == 3.0f) {
        float brush = valueNoise2D(float2(p.x * 48.0f + p.z * 48.0f, p.y * 6.0f));
        albedo = mix(float3(0.74f, 0.56f, 0.24f), float3(0.96f, 0.78f, 0.36f), brush);
        roughness = 0.16f + 0.12f * brush;
        metallic = 0.94f;
    }

    float ao = calcAOSanctuary(p, N, time);

    float3 L1 = amberPos - p; float d1 = length(L1); L1 /= d1;
    float3 L2 = cyanPos - p;  float d2 = length(L2); L2 /= d2;
    float shKey = calcSoftShadowSanctuary(p + N * 0.015f, keyDir, 0.04f, 12.0f, time);
    float sh1   = calcSoftShadowSanctuary(p + N * 0.015f, L1, 0.05f, d1 - 0.15f, time);
    float sh2   = calcSoftShadowSanctuary(p + N * 0.015f, L2, 0.05f, d2 - 0.15f, time);

    float3 col = evaluatePBR(N, V, keyDir, albedo, roughness, metallic, float3(0.90f, 0.95f, 1.15f) * 1.10f) * shKey;
    col += evaluatePBR(N, V, L1, albedo, roughness, metallic, amberRad / (1.0f + d1 * d1 * 0.38f)) * sh1;
    col += evaluatePBR(N, V, L2, albedo, roughness, metallic, cyanRad / (1.0f + d2 * d2 * 0.38f)) * sh2;

    // Physically plausible Voronoï spectral dispersion caustics beneath the crystal sphere!
    if (matID == 1.0f) {
        float2 cDelta = p.xz - float2(0.05f, 1.32f);
        float cDist = length(cDelta);
        float env = exp(-pow(cDist * 1.55f, 2.0f));
        if (env > 0.01f) {
            float cR = pow(voronoiCaustic(cDelta * 3.8f + float2(time * 0.18f, 0.0f)), 3.0f);
            float cG = pow(voronoiCaustic(cDelta * 4.0f + float2(time * 0.18f + 0.05f, 0.04f)), 3.0f);
            float cB = pow(voronoiCaustic(cDelta * 4.2f + float2(time * 0.18f + 0.10f, 0.08f)), 3.0f);
            float focal = exp(-pow((cDist - 0.42f) * 4.5f, 2.0f)) * 0.55f;
            col += (float3(cR, cG, cB) * 1.85f + float3(0.55f, 0.78f, 1.0f) * focal) * env;
        }
    }

    if (enableMultiBounceGI) {
        float3 bounceAmber = float3(1.0f, 0.46f, 0.12f) * (0.58f / (1.0f + 0.16f * d1 * d1)) * (0.5f + 0.5f * dot(N, L1));
        float3 bounceCyan  = float3(0.10f, 0.80f, 1.0f) * (0.58f / (1.0f + 0.16f * d2 * d2)) * (0.5f + 0.5f * dot(N, L2));
        float3 skyDome = mix(float3(0.025f, 0.04f, 0.08f), float3(0.11f, 0.18f, 0.34f), 0.5f + 0.5f * N.y);
        float3 nebVec = float3(1.42f, 1.44f, -0.15f) - p;
        float nebD = length(nebVec);
        float3 bounceNeb = float3(0.75f, 0.42f, 1.0f) * (0.45f / (1.0f + nebD * nebD * 0.50f));
        col += albedo * (bounceAmber + bounceCyan + bounceNeb + skyDome) * (1.0f - metallic * 0.65f) * ao;
    } else {
        col += albedo * float3(0.008f, 0.011f, 0.018f) * ao;
    }
    return col;
}

kernel void ep48_obsidian_sanctuary_svdag_3dgrt_rc(
    texture2d<float, access::write> outHDR [[texture(0)]],
    constant FrameUniforms &u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
    float2 p = uv * 2.0f - 1.0f;
    p.y = -p.y;
    p.x *= u.aspect;
    float t = u.time;

    float camAngle = -0.30f + 0.66f * sin(t * 0.26f);
    float camRad = 4.60f - 0.82f * smoothstep(8.5f, 12.5f, t) + 0.72f * smoothstep(13.0f, 16.0f, t);
    float3 ro = float3(sin(camAngle) * camRad, 1.62f + 0.25f * cos(t * 0.35f), cos(camAngle) * camRad + 0.35f);
    float3 ta = float3(0.05f, 1.15f, -0.15f);
    float3x3 cam = setCamera(ro, ta, 0.0f);
    float3 rd = normalize(cam * float3(p, 1.85f));

    float giSplitX = -1.0f;
    bool enableGI = true;
    bool showRCProbes = (t >= 4.4f && t < 8.8f);
    if (t >= 5.2f && t < 8.8f) {
        giSplitX = 0.5f + 0.36f * sin((t - 5.2f) * 1.45f);
        enableGI = (uv.x >= giSplitX);
    }

    float dist = 0.02f;
    float matID = 0.0f;
    bool hit = false;
    for (int i = 0; i < 110; i++) {
        float2 res = mapSanctuary(ro + rd * dist, t, true);
        if (res.x < 0.0012f * (1.0f + dist * 0.22f)) {
            hit = true;
            matID = res.y;
            break;
        }
        dist += res.x * 0.92f;
        if (dist > 26.0f) break;
    }

    // Deep atmospheric obsidian twilight backdrop
    float3 bg = mix(float3(0.008f, 0.013f, 0.028f), float3(0.032f, 0.055f, 0.105f), clamp(rd.y * 1.5f + 0.25f, 0.0f, 1.0f));
    float3 col = bg;

    float4 gPrim = trace3DGRTGaussians(ro, rd, hit ? dist : 25.0f, t);

    if (hit) {
        float3 hp = ro + rd * dist;
        float3 N = calcSanctuaryNormal(hp, t, true);
        float3 V = -rd;

        if (matID == 6.0f) {
            float cosI = max(dot(V, N), 0.0f);
            float F = 0.045f + 0.955f * pow(1.0f - cosI, 5.0f);
            float3 refrRGB = float3(0.0f);
            float3 iors = float3(1.48f, 1.52f, 1.57f);
            for (int ch = 0; ch < 3; ch++) {
                float3 rDir = refract(rd, N, 1.0f / iors[ch]);
                float3 sc = float3(0.05f, 0.68f, 1.32f);
                float3 exitP = hp + rDir * max(0.15f, -2.0f * dot(hp - sc, rDir));
                float3 exitN = normalize(exitP - sc);
                float3 outDir = refract(rDir, -exitN, iors[ch]);
                if (length(outDir) < 0.01f) outDir = reflect(rDir, -exitN);
                float rt = 0.04f;
                float3 rc = bg;
                for (int s = 0; s < 42; s++) {
                    float2 rr = mapSanctuary(exitP + outDir * rt, t, false);
                    if (rr.x < 0.004f) {
                        float3 rhp = exitP + outDir * rt;
                        float3 rN = calcSanctuaryNormal(rhp, t, false);
                        rc = shadeSanctuarySurface(rhp, rN, -outDir, rr.y, t, enableGI);
                        break;
                    }
                    rt += rr.x;
                    if (rt > 16.0f) break;
                }
                float4 gRefr = trace3DGRTGaussians(exitP, outDir, rt, t);
                rc = rc * (1.0f - gRefr.a) + gRefr.rgb;
                refrRGB[ch] = rc[ch];
            }
            float3 reflD = reflect(rd, N);
            float rt = 0.04f;
            float3 reflC = bg;
            for (int s = 0; s < 36; s++) {
                float2 rr = mapSanctuary(hp + reflD * rt, t, false);
                if (rr.x < 0.004f) {
                    float3 rhp = hp + reflD * rt;
                    float3 rN = calcSanctuaryNormal(rhp, t, false);
                    reflC = shadeSanctuarySurface(rhp, rN, -reflD, rr.y, t, enableGI);
                    break;
                }
                rt += rr.x;
                if (rt > 16.0f) break;
            }
            float4 gRefl = trace3DGRTGaussians(hp, reflD, rt, t);
            reflC = reflC * (1.0f - gRefl.a) + gRefl.rgb;
            col = mix(refrRGB * float3(0.95f, 0.98f, 1.0f), reflC, F)
                + float3(0.95f, 0.98f, 1.0f) * pow(max(dot(reflD, normalize(float3(0.32f, 0.80f, 0.50f))), 0.0f), 110.0f) * 2.2f;
        } else {
            col = shadeSanctuarySurface(hp, N, V, matID, t, enableGI);
            float reflStrength = (matID == 1.0f) ? mix(0.28f, 0.88f, smoothstep(0.42f, 0.62f, valueNoise2D(hp.xz * 0.65f + float2(1.2f, 3.4f)))) :
                                 (matID == 3.0f ? 0.72f : 0.38f);
            if (matID != 4.0f && matID != 5.0f && reflStrength > 0.1f) {
                float3 reflD = reflect(rd, N);
                float rt = 0.03f;
                float3 reflC = bg;
                bool rHit = false;
                for (int s = 0; s < 48; s++) {
                    float2 rr = mapSanctuary(hp + reflD * rt, t, true);
                    if (rr.x < 0.0035f) {
                        float3 rhp = hp + reflD * rt;
                        float3 rN = calcSanctuaryNormal(rhp, t, true);
                        reflC = (rr.y == 6.0f) ? float3(0.55f, 0.78f, 1.0f) : shadeSanctuarySurface(rhp, rN, -reflD, rr.y, t, enableGI);
                        rHit = true;
                        break;
                    }
                    rt += rr.x * 0.95f;
                    if (rt > 16.0f) break;
                }
                float4 gSec = trace3DGRTGaussians(hp + N * 0.01f, reflD, rHit ? rt : 16.0f, t);
                reflC = reflC * (1.0f - gSec.a) + gSec.rgb;
                float fres = 0.07f + 0.93f * pow(1.0f - max(dot(V, N), 0.0f), 4.0f);
                col = mix(col, reflC, clamp(reflStrength * fres * 1.15f, 0.0f, 0.90f));
            }
        }

        if (showRCProbes && matID == 1.0f && uv.x >= max(giSplitX, 0.0f)) {
            float rDist = length(hp.xz - float2(0.0f, -0.1f));
            float cascadeLevel = floor(log2(max(rDist * 1.1f, 1.0f)));
            float ringEdge = abs(fract(log2(max(rDist * 1.1f, 1.0f))) - 0.5f);
            float ringGlow = smoothstep(0.46f, 0.50f, ringEdge);
            float probeGrid = smoothstep(0.065f, 0.018f, length(fract(hp.xz * (2.0f / exp2(min(cascadeLevel, 2.0f)))) - 0.5f));
            float3 rcCol = mix(float3(0.06f, 0.95f, 0.80f), float3(1.0f, 0.65f, 0.14f), clamp(cascadeLevel / 3.0f, 0.0f, 1.0f));
            col += rcCol * (ringGlow * 0.95f + probeGrid * 1.45f) * 0.72f;
        }

        float fog = 1.0f - exp(-dist * dist * 0.0055f);
        col = mix(col, float3(0.012f, 0.020f, 0.042f), clamp(fog, 0.0f, 0.82f));
    }

    col = col * (1.0f - gPrim.a) + gPrim.rgb;

    float3 barA = float3(-2.85f, 1.78f, -1.55f);
    float3 barC = float3(2.85f, 1.78f, -1.55f);
    float dRayA = length(cross(barA - ro, rd));
    float dRayC = length(cross(barC - ro, rd));
    col += float3(1.0f, 0.50f, 0.14f) * exp(-dRayA * 2.5f) * 0.18f;
    col += float3(0.10f, 0.80f, 1.0f) * exp(-dRayC * 2.5f) * 0.18f;

    if (giSplitX > 0.0f) {
        float sd = abs(uv.x - giSplitX);
        col += float3(1.0f, 0.86f, 0.35f) * exp(-sd * 260.0f) * 2.4f;
    }

    outHDR.write(float4(max(col, float3(0.0f)), 1.0f), gid);
}

// ============================================================================
// EPISODE 49: UNIFIED NEXT-GEN PIPELINE — ORBITAL PLANET -> NANOVDB CLOUDS -> COASTAL MONOLITH
// ============================================================================

inline float3 renderOrbitalPlanet(float2 p, float t) {
    float3 ro = float3(0.0f, 0.32f, 3.85f - smoothstep(0.0f, 5.8f, t) * 1.35f);
    float3 ta = float3(0.28f, -0.10f, 0.0f);
    float3x3 cam = setCamera(ro, ta, -0.07f);
    float3 rd = normalize(cam * float3(p, 1.85f));
    float3 sunDir = normalize(float3(0.76f, 0.34f, 0.55f));

    // Crisp pinpoint astronomical starfield (pure obsidian vacuum + sparse sharp stars!)
    float3 col = float3(0.001f, 0.002f, 0.005f);
    float2 starGrid = float2(atan2(rd.z, rd.x) * 140.0f, asin(clamp(rd.y, -1.0f, 1.0f)) * 140.0f);
    float2 sgI = floor(starGrid);
    float2 sgF = fract(starGrid) - 0.5f;
    float sRnd = hash12(sgI);
    if (sRnd > 0.965f) {
        float2 sOff = (hash22(sgI + 19.3f) - 0.5f) * 0.6f;
        float sd = length(sgF - sOff);
        float bright = smoothstep(0.18f, 0.02f, sd) * pow((sRnd - 0.965f) / 0.035f, 1.8f);
        float3 starTint = mix(float3(0.75f, 0.85f, 1.0f), float3(1.0f, 0.88f, 0.72f), fract(sRnd * 73.1f));
        col += starTint * bright * 2.2f;
    }

    float R = 1.65f;
    float b = dot(ro, rd);
    float c = dot(ro, ro) - R * R;
    float disc = b * b - c;

    float R_atmo = 1.78f;
    float discA = b * b - (dot(ro, ro) - R_atmo * R_atmo);

    if (disc > 0.0f) {
        float tHit = -b - sqrt(disc);
        float3 hp = ro + rd * tHit;
        float3 N = normalize(hp);
        float3 rotN = N;
        rotN.xz = rot2(t * 0.085f + 0.65f) * rotN.xz;

        float continent = fbm3D(rotN * 3.1f + float3(1.2f, 0.4f, 2.1f), 6);
        float detail = fbm3D(rotN * 16.0f, 4);
        float landMask = smoothstep(0.505f, 0.530f, continent);
        float mtnMask = smoothstep(0.61f, 0.76f, continent);
        float polarIce = smoothstep(0.73f, 0.88f, abs(N.y) + 0.08f * detail);

        float3 oceanCol = mix(float3(0.008f, 0.038f, 0.13f), float3(0.018f, 0.11f, 0.24f), smoothstep(0.42f, 0.51f, continent));
        float3 landCol = mix(float3(0.045f, 0.13f, 0.05f), float3(0.24f, 0.20f, 0.13f), smoothstep(0.54f, 0.67f, continent));
        landCol = mix(landCol, float3(0.86f, 0.90f, 0.96f), mtnMask * 0.88f);
        float3 surfAlb = mix(oceanCol, landCol, landMask);
        surfAlb = mix(surfAlb, float3(0.92f, 0.96f, 1.0f), polarIce);

        // Swirling NanoVDB planetary cyclone clouds
        float3 cloudP = rotN * 4.4f + float3(t * 0.04f, 0.0f, -t * 0.025f);
        float cNoise = fbm3D(cloudP + 0.52f * fbm3D(cloudP * 2.2f, 3), 5);
        float clouds = smoothstep(0.49f, 0.72f, cNoise);
        float3 cShadowP = (rotN + sunDir * 0.026f) * 4.4f + float3(t * 0.04f, 0.0f, -t * 0.025f);
        float cloudShadow = 1.0f - smoothstep(0.50f, 0.72f, fbm3D(cShadowP, 4)) * 0.68f;

        float NdotL = max(dot(N, sunDir), 0.0f);
        float terminator = smoothstep(-0.14f, 0.25f, dot(N, sunDir));
        float3 sunRad = float3(2.65f, 2.38f, 2.05f);

        float3 H = normalize(-rd + sunDir);
        float oceanSpec = (1.0f - landMask) * (1.0f - polarIce) * (1.0f - clouds) * pow(max(dot(N, H), 0.0f), 140.0f) * 2.4f;

        float nightMask = smoothstep(0.06f, -0.18f, dot(N, sunDir));
        float cities = landMask * (1.0f - polarIce) * smoothstep(0.73f, 0.85f, valueNoise3D(rotN * 52.0f)) * nightMask;

        col = surfAlb * sunRad * NdotL * cloudShadow + sunRad * oceanSpec;
        col = mix(col, float3(0.95f, 0.97f, 1.0f) * sunRad * (NdotL * 0.95f + 0.03f), clouds * 0.86f);
        col += float3(1.0f, 0.68f, 0.24f) * cities * 1.65f;

        // Crisp subtle orbital CBT geodesic meshlet pulse along the terminator
        float gridPulse = smoothstep(1.5f, 2.3f, t) * (1.0f - smoothstep(3.8f, 4.7f, t));
        if (gridPulse > 0.01f) {
            float2 sphUV = float2(atan2(rotN.z, rotN.x) * 8.0f, asin(clamp(rotN.y, -1.0f, 1.0f)) * 8.0f);
            float2 gu = fract(sphUV);
            float gLine = 1.0f - smoothstep(0.010f, 0.036f, min(min(gu.x, 1.0f - gu.x), min(gu.y, 1.0f - gu.y)));
            float diag = 1.0f - smoothstep(0.010f, 0.036f, abs(gu.x - gu.y) * 0.707f);
            float termBand = exp(-pow(dot(N, sunDir) * 3.8f, 2.0f));
            col += float3(0.10f, 0.94f, 1.0f) * (gLine + diag * 0.7f) * termBand * gridPulse * 1.65f;
        }

        float fres = pow(1.0f - max(dot(-rd, N), 0.0f), 3.8f);
        col += float3(0.14f, 0.50f, 1.0f) * fres * (0.20f + 1.45f * terminator);
    }

    if (discA > 0.0f && disc < 0.0f) {
        float tClosest = -b;
        float3 pA = ro + rd * tClosest;
        float h = (length(pA) - R) / (R_atmo - R);
        float limb = exp(-max(h, 0.0f) * 6.2f);
        float sunSide = smoothstep(-0.25f, 0.55f, dot(normalize(pA), sunDir));
        col += float3(0.18f, 0.56f, 1.0f) * limb * (0.18f + 1.95f * sunSide);
    }
    return col;
}

// Dramatic high-contrast sunlit NanoVDB Cumulus Cloud Canyon over deep cobalt sky & shimmering sea!
inline float3 renderVolumetricCloudCanyon(float2 p, float t) {
    float lt = t - 5.5f;
    float3 ro = float3(sin(lt * 0.42f) * 1.4f, 3.1f - lt * 0.14f, lt * 5.2f);
    float3 ta = ro + float3(cos(lt * 0.32f) * 0.45f, -0.16f, 5.0f);
    float3x3 cam = setCamera(ro, ta, sin(lt * 0.35f) * 0.055f);
    float3 rd = normalize(cam * float3(p, 1.72f));
    float3 sunDir = normalize(float3(0.55f, 0.34f, 0.76f));
    float3 sunCol = float3(2.85f, 1.78f, 1.05f);

    // Rich azure sky above + deep sunlit turquoise ocean shimmering far below the cloud corridor!
    float3 bg = evaluateSky(rd, sunDir, sunCol, float3(0.88f, 0.56f, 0.38f));
    if (rd.y < -0.02f) {
        float tSea = (-6.5f - ro.y) / rd.y;
        float3 sp = ro + rd * tSea;
        float wave = valueNoise2D(sp.xz * 0.45f + t * 0.5f);
        float3 seaCol = mix(float3(0.015f, 0.075f, 0.16f), float3(0.06f, 0.22f, 0.34f), wave);
        float glint = pow(max(dot(reflect(rd, float3(0,1,0)), sunDir), 0.0f), 28.0f) * 1.4f;
        bg = mix(seaCol + sunCol * glint * 0.65f, float3(0.52f, 0.66f, 0.85f), 1.0f - exp(-tSea * 0.015f));
    }

    float trans = 1.0f;
    float3 accum = float3(0.0f);
    float cosTheta = dot(rd, sunDir);
    float g = 0.76f;
    float hg = (1.0f - g * g) / (4.0f * 3.14159f * pow(max(1.0f + g * g - 2.0f * g * cosTheta, 0.05f), 1.5f));
    float phase = mix(0.22f, hg * 2.6f, 0.72f);

    float rayT = 2.0f;
    for (int i = 0; i < 48; i++) {
        float3 pos = ro + rd * rayT;
        float corridorX = pos.x - sin(pos.z * 0.08f) * 2.0f;
        // Sculpted towering cumulus walls on LEFT and RIGHT + cloud floor, open blue sky canyon in middle!
        float canyonWall = smoothstep(2.4f, 5.2f, abs(corridorX));
        float lowerDeck  = 1.0f - smoothstep(-1.8f, 1.4f, pos.y);
        float verticalEnv = smoothstep(-3.8f, -0.5f, pos.y) * (1.0f - smoothstep(4.2f, 7.8f, pos.y));
        float n = fbm3D(pos * 0.24f + float3(0.0f, 0.0f, -t * 0.12f), 4);
        float shape = max(canyonWall, lowerDeck * 0.78f) * verticalEnv;
        float dens = max(0.0f, (n - 0.44f) * 3.2f) * shape;
        if (dens > 0.008f) {
            float sDens = max(0.0f, (fbm3D((pos + sunDir * 2.1f) * 0.24f, 3) - 0.42f) * 3.0f);
            float beer = exp(-sDens * 3.4f);
            float powder = 1.0f - exp(-dens * 4.8f);
            float3 directL = sunCol * beer * mix(0.42f, 1.65f, powder) * (0.45f + phase);
            // Deep indigo-slate shadowed cloud bellies vs sunlit golden-white tops!
            float3 ambL = mix(float3(0.08f, 0.14f, 0.28f), float3(0.74f, 0.56f, 0.46f), clamp((pos.y + 2.0f) / 6.5f, 0.0f, 1.0f)) * 0.58f;
            float dt = 0.46f + rayT * 0.025f;
            float alpha = 1.0f - exp(-dens * dt * 0.95f);
            accum += trans * (directL + ambL) * alpha;
            trans *= (1.0f - alpha);
            if (trans < 0.02f) break;
        }
        rayT += 0.46f + rayT * 0.025f;
    }
    return bg * trans + accum;
}

// Craggy eroded coastal basalt sea stacks + sleek dark-chrome & brushed-gold floating monolith
inline float mapSeaMonolith(float3 p, float time, thread float &matOut) {
    float2 q = p.xz;
    // Eroded jagged sea stack spires
    float rockRough = fbmAlpine(p.xz * 0.52f + float2(p.y * 0.14f, -p.y * 0.11f), 5) * 1.15f
                    + valueNoise2D(p.xz * 2.4f + p.y * 1.2f) * 0.22f;
    float s1 = length(q - float2(-4.5f, 7.6f)) - (2.15f - 0.26f * max(p.y, 0.0f)) - rockRough * 0.72f;
    float s2 = length(q - float2(4.9f, 9.2f))  - (2.45f - 0.24f * max(p.y, 0.0f)) - rockRough * 0.75f;
    float s3 = length(q - float2(0.9f, 16.5f)) - (3.55f - 0.22f * max(p.y, 0.0f)) - rockRough * 0.85f;
    float dStacks = min(s1, min(s2, s3));
    dStacks = max(dStacks, p.y - (5.4f + rockRough * 1.4f));

    // Sleek dark-titanium & brushed-gold orbital architectural monolith ring
    float3 center = float3(0.0f, 2.38f + 0.14f * sin(time * 1.05f), 6.2f);
    float3 rp = p - center;
    rp.xz = rot2(time * 0.30f) * rp.xz;
    rp.xy = rot2(0.32f) * rp.xy;
    float dRing = sdTorus(rp, float2(1.42f, 0.17f));
    float3 rp2 = p - center;
    rp2.yz = rot2(-time * 0.25f) * rp2.yz;
    float dInner = sdTorus(rp2, float2(1.06f, 0.065f));
    float dCore = length(p - center) - 0.36f;

    matOut = 1.0f;
    float d = dStacks;
    if (dRing < d) { d = dRing; matOut = 2.0f; }
    if (dInner < d) { d = dInner; matOut = 4.0f; }
    if (dCore < d) { d = dCore; matOut = 3.0f; }
    return d;
}

inline float3 renderCoastalMonolith(float2 p, float t) {
    float lt = t - 11.0f;
    float3 ro = float3(sin(lt * 0.28f) * 2.1f, 1.92f - 0.12f * sin(lt * 0.35f), -0.6f + lt * 0.48f);
    float3 ta = float3(0.0f, 2.08f, 6.2f);
    float3x3 cam = setCamera(ro, ta, 0.0f);
    float3 rd = normalize(cam * float3(p, 1.78f));
    float3 sunDir = normalize(float3(0.36f, 0.15f, 0.92f));
    float3 sunCol = float3(2.95f, 1.48f, 0.76f);
    float3 horCol = float3(0.96f, 0.46f, 0.24f);

    float3 col = evaluateSky(rd, sunDir, sunCol, horCol);
    float3 cl = float3(0.0f);
    float ca = volumetricCloudLayer(ro, rd, sunDir, t, cl);
    col = col * (1.0f - ca) + cl;

    float d = 0.1f;
    float mat = 0.0f;
    bool hit = false;
    for (int i = 0; i < 104; i++) {
        float h = mapSeaMonolith(ro + rd * d, t, mat);
        if (h < 0.003f * d) { hit = true; break; }
        d += h * 0.58f;
        if (d > 58.0f) break;
    }

    float tOcean = -ro.y / rd.y;
    bool hitOcean = (rd.y < -0.001f) && (tOcean > 0.1f) && (tOcean < 75.0f) && (!hit || tOcean < d);

    if (hitOcean) {
        float3 wp = ro + rd * tOcean;
        float2 u1 = wp.xz * 0.72f + float2(t * 0.58f, -t * 0.40f);
        float2 u2 = wp.xz * 2.15f + float2(-t * 0.75f, t * 0.65f);
        float2 u3 = wp.xz * 5.40f + float2(t * 1.15f, t * 0.88f);
        float h0 = valueNoise2D(u1) * 0.55f + valueNoise2D(u2) * 0.30f + valueNoise2D(u3) * 0.15f;
        float hx = valueNoise2D(u1 + float2(0.045f, 0.0f)) * 0.55f + valueNoise2D(u2 + float2(0.045f, 0.0f)) * 0.30f + valueNoise2D(u3 + float2(0.045f, 0.0f)) * 0.15f;
        float hz = valueNoise2D(u1 + float2(0.0f, 0.045f)) * 0.55f + valueNoise2D(u2 + float2(0.0f, 0.045f)) * 0.30f + valueNoise2D(u3 + float2(0.0f, 0.045f)) * 0.15f;
        float3 wN = normalize(float3((h0 - hx) * 0.65f, 1.0f, (h0 - hz) * 0.65f));

        float3 reflD = reflect(rd, wN);
        reflD.y = max(reflD.y, 0.01f);
        float3 reflC = evaluateSky(reflD, sunDir, sunCol, horCol);
        float rt = 0.25f;
        for (int i = 0; i < 36; i++) {
            float rm = 0.0f;
            float rh = mapSeaMonolith(wp + reflD * rt, t, rm);
            if (rh < 0.025f) {
                reflC = (rm == 3.0f) ? float3(2.4f, 1.4f, 0.55f) :
                        (rm == 4.0f ? float3(0.95f, 0.75f, 0.32f) :
                        (rm == 2.0f ? float3(0.25f, 0.32f, 0.42f) : float3(0.04f, 0.045f, 0.055f)));
                break;
            }
            rt += max(0.16f, rh * 0.75f);
            if (rt > 26.0f) break;
        }

        // White ocean surf foam where waves meet sea stacks!
        float dm = 0.0f;
        float rockProx = mapSeaMonolith(wp, t, dm);
        float surfFoam = smoothstep(0.65f, 0.04f, rockProx) * smoothstep(0.32f, 0.72f, valueNoise2D(wp.xz * 4.5f + float2(t * 0.8f, -t * 0.5f)));

        float F = 0.02f + 0.98f * pow(1.0f - max(dot(-rd, wN), 0.0f), 5.0f);
        float3 deepWater = float3(0.008f, 0.036f, 0.068f);
        float3 sssTurquoise = float3(0.03f, 0.24f, 0.28f) * pow(max(dot(rd, sunDir), 0.0f), 3.0f) * (0.35f + 0.65f * h0);
        float3 H = normalize(-rd + sunDir);
        float sunSpark = pow(max(dot(wN, H), 0.0f), 360.0f) * 10.5f;
        col = mix(deepWater + sssTurquoise, reflC, clamp(F * 1.15f, 0.07f, 0.96f)) + sunCol * sunSpark;
        col = mix(col, float3(0.88f, 0.90f, 0.94f) * (0.45f + 0.55f * sunCol * 0.45f), surfFoam * 0.82f);

        float fog = 1.0f - exp(-tOcean * 0.017f);
        col = mix(col, horCol * 0.78f, fog);
        return col;
    }

    if (hit) {
        float3 hp = ro + rd * d;
        float e = 0.010f;
        float dm = 0.0f;
        float3 N = normalize(float3(
            mapSeaMonolith(hp + float3(e,0,0), t, dm) - mapSeaMonolith(hp - float3(e,0,0), t, dm),
            mapSeaMonolith(hp + float3(0,e,0), t, dm) - mapSeaMonolith(hp - float3(0,e,0), t, dm),
            mapSeaMonolith(hp + float3(0,0,e), t, dm) - mapSeaMonolith(hp - float3(0,0,e), t, dm)
        ));
        float3 V = -rd;
        if (mat == 1.0f) {
            // Craggy wet basalt cliff face with micro-strata normal detail
            float microN = valueNoise2D(hp.xz * 7.5f + hp.y * 4.5f);
            float microX = valueNoise2D(hp.xz * 7.5f + hp.y * 4.5f + float2(0.12f, 0.0f));
            N = normalize(N + float3(microN - microX, (microN - 0.5f) * 0.35f, microX - microN) * 0.45f);
            float wet = 1.0f - smoothstep(0.0f, 1.55f, hp.y);
            float strata = 0.5f + 0.5f * sin(hp.y * 9.0f + microN * 4.0f);
            float3 alb = mix(float3(0.05f, 0.055f, 0.068f), float3(0.14f, 0.13f, 0.12f), strata);
            alb *= mix(1.0f, 0.36f, wet);
            col = evaluatePBR(N, V, sunDir, alb, mix(0.76f, 0.14f, wet), 0.04f, sunCol * 2.25f);
            col += alb * (float3(0.12f, 0.22f, 0.38f) * 0.42f + horCol * 0.28f * max(0.0f, -N.y + 0.45f));
        } else if (mat == 2.0f) {
            // Sleek hyperrealistic dark-titanium aerospace alloy with subtle oil-slick thin-film glint
            float cosV = max(dot(N, V), 0.0f);
            float3 thinFilm = mix(float3(0.18f, 0.22f, 0.28f), float3(0.32f, 0.58f, 0.72f), pow(1.0f - cosV, 2.2f));
            float3 reflD = reflect(rd, N);
            float3 env = evaluateSky(reflD, sunDir, sunCol, horCol);
            col = evaluatePBR(N, V, sunDir, thinFilm, 0.11f, 0.96f, sunCol * 2.4f) + env * thinFilm * 0.95f;
        } else if (mat == 4.0f) {
            // Inner brushed-gold precision gimbal ring
            float3 gold = float3(0.95f, 0.74f, 0.32f);
            float3 env = evaluateSky(reflect(rd, N), sunDir, sunCol, horCol);
            col = evaluatePBR(N, V, sunDir, gold, 0.14f, 0.96f, sunCol * 2.4f) + env * gold * 0.65f;
        } else {
            // Luminous Radiance-Cascade Solar Core
            float fres = pow(1.0f - max(dot(N, V), 0.0f), 2.2f);
            col = mix(float3(3.4f, 2.1f, 0.95f), float3(0.28f, 0.92f, 1.0f) * 2.6f, fres);
        }
        float fog = 1.0f - exp(-d * 0.016f);
        col = mix(col, horCol * 0.78f, fog);
    }
    return col;
}

kernel void ep49_orbital_clouds_fjord_unified(
    texture2d<float, access::write> outHDR [[texture(0)]],
    constant FrameUniforms &u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
    float2 p = uv * 2.0f - 1.0f;
    p.y = -p.y;
    p.x *= u.aspect;
    float t = u.time;

    float3 col;
    if (t < 5.2f) {
        col = renderOrbitalPlanet(p, t);
    } else if (t < 6.0f) {
        float w = smoothstep(5.2f, 6.0f, t);
        col = mix(renderOrbitalPlanet(p, t), renderVolumetricCloudCanyon(p, t), w);
    } else if (t < 10.6f) {
        col = renderVolumetricCloudCanyon(p, t);
    } else if (t < 11.4f) {
        float w = smoothstep(10.6f, 11.4f, t);
        col = mix(renderVolumetricCloudCanyon(p, t), renderCoastalMonolith(p, t), w);
    } else {
        col = renderCoastalMonolith(p, t);
    }
    outHDR.write(float4(max(col, float3(0.0f)), 1.0f), gid);
}

// ============================================================================
// PASS 2 & 3: TRUE SEPARABLE GAUSSIAN BLOOM (ZERO GHOSTING!) + ACES FILMIC GRADE
// ============================================================================

kernel void bloom_extract_horiz(
    texture2d<float, access::read> inHDR [[texture(0)]],
    texture2d<float, access::write> outBlurH [[texture(1)]],
    constant FrameUniforms &u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    int2 dims = int2(u.width, u.height);
    int2 p = int2(gid);
    float3 acc = float3(0.0f);
    float wSum = 0.0f;
    for (int dx = -12; dx <= 12; dx++) {
        float w = exp(-float(dx * dx) / 36.0f);
        float3 s = inHDR.read(uint2(clamp(p + int2(dx * 2, 0), int2(0), dims - 1))).rgb;
        float lum = dot(s, float3(0.2126f, 0.7152f, 0.0722f));
        float softKnee = max(0.0f, lum - 1.05f) / max(lum + 0.15f, 1e-4f);
        acc += s * softKnee * w;
        wSum += w;
    }
    outBlurH.write(float4(acc / wSum, 1.0f), gid);
}

inline float3 acesFilmic(float3 x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

kernel void postprocess_agx_bloom(
    texture2d<float, access::read> inHDR [[texture(0)]],
    texture2d<float, access::read> inBlurH [[texture(1)]],
    device uchar4 *outRGBA [[buffer(0)]],
    constant FrameUniforms &u [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    int2 dims = int2(u.width, u.height);
    int2 p = int2(gid);
    float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
    float2 centered = uv - 0.5f;
    float r2 = dot(centered, centered);

    // Subtle lens optical chromatic aberration toward edges
    int2 caOff = int2(centered * 2.2f);
    float r = inHDR.read(uint2(clamp(p + caOff, int2(0), dims - 1))).r;
    float g = inHDR.read(uint2(p)).g;
    float b = inHDR.read(uint2(clamp(p - caOff, int2(0), dims - 1))).b;
    float3 hdr = float3(r, g, b);

    // Smooth vertical Gaussian bloom completion (zero discrete echoes!)
    float3 bloom = float3(0.0f);
    float wSum = 0.0f;
    for (int dy = -10; dy <= 10; dy++) {
        float w = exp(-float(dy * dy) / 28.0f);
        bloom += inBlurH.read(uint2(clamp(p + int2(0, dy * 2), int2(0), dims - 1))).rgb * w;
        wSum += w;
    }
    hdr += (bloom / wSum) * 0.48f;

    // Cinematic vignette + crisp exposure
    hdr *= 1.04f * (1.0f - 0.30f * r2);

    // ACES Filmic Tone Mapping + true sRGB OETF + gentle cinema contrast punch
    float3 ldr = acesFilmic(hdr);
    ldr = pow(max(ldr, float3(0.0f)), float3(1.0f / 2.2f));
    ldr = clamp((ldr - 0.5f) * 1.06f + 0.5f, 0.0f, 1.0f);

    // Fine organic 35mm film grain
    float grain = (hash12(float2(gid) + float(u.frameIndex) * 17.3f) - 0.5f) * 0.011f;
    ldr = clamp(ldr + grain, 0.0f, 1.0f);

    uchar4 px = uchar4(
        uchar(clamp(ldr.r * 255.0f, 0.0f, 255.0f)),
        uchar(clamp(ldr.g * 255.0f, 0.0f, 255.0f)),
        uchar(clamp(ldr.b * 255.0f, 0.0f, 255.0f)),
        255
    );
    outRGBA[gid.y * u.width + gid.x] = px;
}
