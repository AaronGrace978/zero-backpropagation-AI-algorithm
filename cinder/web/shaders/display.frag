#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;

uniform usampler2D uState;
uniform sampler2D uLight;
uniform sampler2D uBackdrop;
uniform sampler2D uBasalt;
uniform ivec2 uSize;
uniform vec2 uView;
uniform int uInputShift;
uniform uint uTick;
uniform bool uCinematic;
out vec4 color;

uint grainHash(ivec2 p) {
    uint h = uint(p.x) * 0x9e3779b9u ^ uint(p.y) * 0x85ebca6bu;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    return h ^ (h >> 15u);
}

uint material(ivec2 p) {
    ivec2 q = clamp(p, ivec2(0), uSize - 1) + uInputShift;
    int lane = (q.x & 1) + (q.y & 1) * 2;
    return texelFetch(uState, q / 2, 0)[lane] & 255u;
}

float surfaceNoise(vec2 q) {
    ivec2 p = ivec2(floor(q));
    vec2 f = fract(q);
    f = f * f * (3.0 - 2.0 * f);
    vec4 n = vec4(grainHash(p) & 1023u,
                  grainHash(p + ivec2(1, 0)) & 1023u,
                  grainHash(p + ivec2(0, 1)) & 1023u,
                  grainHash(p + ivec2(1, 1)) & 1023u) / 1023.0;
    return mix(mix(n.x, n.y, f.x), mix(n.z, n.w, f.x), f.y);
}

vec3 inspect(uint m, vec2 world, float grain) {
    if (m == 0u) {
        return vec3(0.027, 0.039, 0.058) + (min(mod(world.x, 24.0), mod(world.y, 24.0)) < 0.6 ? 0.018 : 0.0);
    }
    vec3 palette = vec3(0.88, 0.44, 0.12);
    if (m == 2u) palette = vec3(0.10, 0.54, 0.84);
    if (m == 3u) palette = vec3(0.28, 0.34, 0.43);
    if (m == 4u) palette = vec3(1.0, 0.28, 0.07);
    if (m == 5u) palette = vec3(0.55, 0.77, 0.30);
    if (m == 6u) palette = vec3(0.61, 0.40, 0.83);
    if (m == 7u) palette = vec3(0.40, 0.55, 0.67);
    if (m == 8u) palette = vec3(1.0, 0.65, 0.16);
    if (m == 9u) palette = vec3(0.39, 0.29, 0.50);
    return palette * (0.86 + 0.23 * grain);
}

void main() {
    vec2 uv = gl_FragCoord.xy / uView;
    vec2 world = uv * vec2(uSize);
    ivec2 p = ivec2(world);
    uint m = material(p);
    float grain = float(grainHash(p) & 255u) / 255.0;
    if (!uCinematic) {
        color = vec4(inspect(m, world, grain), 1.0);
        return;
    }

    float t = float(uTick) * 0.035;
    vec3 light = texture(uLight, uv).rgb;
    vec2 view = vec2(uv.x, 1.0 - uv.y);
    vec2 haze = vec2(sin(uv.y * 136.0 + t * 1.8), cos(uv.x * 62.0 + t * 2.0)) * light.r * 0.006;
    vec3 atmosphere = texture(uBackdrop, view + haze).rgb * vec3(0.82, 0.90, 0.98);
    vec3 rgb = atmosphere;
    if (m == 1u || m == 6u) {
        vec3 sand = m == 1u ? vec3(0.86, 0.51, 0.225) : vec3(0.63, 0.43, 0.84);
        if (material(p + ivec2(0, 1)) == 0u) sand *= 1.23;
        float strata = 0.05 * sin(uv.y * 163.0 + sin(uv.x * 88.0) * 1.1);
        rgb = sand * (0.73 + 0.29 * grain + strata);
    } else if (m == 2u) {
        vec2 motion = vec2(sin(uv.y * 129.0 + t * 1.3), cos(uv.x * 87.0 - t)) * 0.009;
        vec3 refracted = texture(uBackdrop, view + motion).rgb;
        float wobble = surfaceNoise(uv * vec2(24.0, 31.0) + vec2(t * 0.13, t * 0.34));
        float caustic = pow(max(0.0, sin(uv.x * 169.0 + uv.y * 183.0 + t * 1.4 +
                          6.0 * wobble)), 11.0) * (0.35 + 0.65 * wobble);
        rgb = mix(refracted * vec3(0.24, 1.0, 1.28), vec3(0.025, 0.37, 0.52), 0.63);
        rgb += caustic * vec3(0.060, 0.19, 0.22) + grain * 0.026;
        if (material(p + ivec2(0, 1)) != 2u && material(p + ivec2(0, 2)) != 2u) {
            rgb += vec3(0.12, 0.28, 0.34);
        }
        if (material(p - ivec2(1, 0)) == 0u) rgb += vec3(0.055, 0.16, 0.19);
    } else if (m == 3u || m == 9u) {
        vec2 rockUv = fract(view * vec2(2.48, 1.85));
        vec3 rock = texture(uBasalt, rockUv).rgb;
        rgb = rock * vec3(0.59, 0.70, 0.82) + vec3(0.012, 0.016, 0.022);
        if (m == 9u) rgb *= vec3(0.68, 0.58, 0.95);
        uint above = material(p + ivec2(0, 1));
        uint upper = material(p + ivec2(0, 3));
        if (above != m) rgb += vec3(0.065, 0.085, 0.09);
        if (upper == 4u) rgb += vec3(0.15, 0.044, 0.013);
        if (upper == 2u) rgb += vec3(0.012, 0.07, 0.089);
    } else if (m == 4u || m == 8u) {
        vec2 flow = uv * vec2(43.0, 56.0) + vec2(t * 0.27, t * 0.33);
        float large = surfaceNoise(flow * 0.27);
        float medium = surfaceNoise(flow * 0.73 + vec2(large * 2.2, large * 2.7));
        float small = surfaceNoise(flow * 1.7 + vec2(large * 4.0, medium * 2.0));
        float heat = 0.47 * large + 0.37 * medium + 0.16 * small;
        float molten = smoothstep(0.26, 0.78, heat);
        float fissure = pow(max(0.0, 1.0 - abs(medium - 0.48) * 5.1), 3.0) * large;
        rgb = mix(vec3(0.33, 0.048, 0.021), vec3(1.0, 0.52, 0.105), molten);
        rgb += fissure * vec3(0.28, 0.21, 0.065);
        if ((material(p + ivec2(0, 1)) == 0u && material(p + ivec2(0, 2)) == 0u) || m == 8u) {
            rgb += vec3(0.18, 0.25, 0.10);
        }
    } else if (m == 5u) {
        float band = pow(max(0.0, sin(uv.x * 164.0 + uv.y * 150.0 + t * 1.13)), 7.0);
        rgb = mix(atmosphere, vec3(0.30, 0.57, 0.16), 0.84) + band * vec3(0.14, 0.24, 0.075);
    } else if (m == 7u) {
        rgb = mix(atmosphere, vec3(0.48, 0.61, 0.65), 0.16 + grain * 0.25);
    }

    rgb += light * (m == 0u || m == 3u || m == 9u ? 0.48 : 0.21);
    float vignette = 1.0 - 0.23 * dot(uv - vec2(0.52, 0.53), uv - vec2(0.52, 0.53));
    color = vec4(clamp(rgb * vignette, 0.0, 1.0), 1.0);
}
