#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform usampler2D uState;
uniform sampler2D uLight;
uniform ivec2 uSize;
uniform vec2 uView;
uniform vec2 uAxis;
uniform int uInputShift;
uniform bool uExtract;
out vec4 color;

vec3 emission(ivec2 p) {
    ivec2 q = clamp(p, ivec2(0), uSize - 1) + uInputShift;
    int lane = (q.x & 1) + (q.y & 1) * 2;
    uint m = texelFetch(uState, q / 2, 0)[lane] & 255u;
    if (m == 4u) return vec3(1.0, 0.39, 0.096);
    if (m == 8u) return vec3(1.0, 0.58, 0.16);
    if (m == 2u) return vec3(0.028, 0.155, 0.22);
    if (m == 5u) return vec3(0.13, 0.32, 0.065);
    return vec3(0.0);
}

void main() {
    vec2 uv = gl_FragCoord.xy / uView;
    vec3 value;
    if (uExtract) {
        ivec2 p = ivec2(uv * vec2(uSize));
        ivec2 d = max(ivec2(vec2(uSize) / uView * 0.43), ivec2(1));
        value = emission(p) * 0.28;
        value += (emission(p - d) + emission(p + d) + emission(p + ivec2(d.x, -d.y))
                  + emission(p + ivec2(-d.x, d.y))) * 0.18;
    } else {
        value = texture(uLight, uv).rgb * 0.204;
        value += (texture(uLight, uv + uAxis).rgb + texture(uLight, uv - uAxis).rgb) * 0.179;
        value += (texture(uLight, uv + 2.0 * uAxis).rgb + texture(uLight, uv - 2.0 * uAxis).rgb) * 0.124;
        value += (texture(uLight, uv + 3.0 * uAxis).rgb + texture(uLight, uv - 3.0 * uAxis).rgb) * 0.067;
        value += (texture(uLight, uv + 4.0 * uAxis).rgb + texture(uLight, uv - 4.0 * uAxis).rgb) * 0.026;
    }
    color = vec4(value, 1.0);
}
