#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;

uniform usampler2D uState;
uniform ivec2 uSize;
uniform ivec2 uFrom;
uniform ivec2 uTo;
uniform uint uTick;
uniform int uMode;
uniform int uInputShift;
uniform int uOutputShift;
uniform int uScene;
uniform uint uMaterial;
uniform float uRadius;
uniform bool uEmit;
layout(location = 0) out uvec4 outState;

const uint EMPTY = 0u;
const uint SAND = 1u;
const uint WATER = 2u;
const uint STONE = 3u;
const uint LAVA = 4u;
const uint ACID = 5u;
const uint POWDER = 6u;
const uint STEAM = 7u;
const uint FIRE = 8u;
const uint OBSIDIAN = 9u;

uint kind(uint cell) { return cell & 255u; }
uint age(uint cell) { return (cell >> 8u) & 255u; }
uint cell(uint material, uint life) { return material | (life << 8u); }

uint hash(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}

uint randomAt(ivec2 p, uint salt) {
    return hash(uint(p.x) * 0x9e3779b9u ^ uint(p.y) * 0x85ebca6bu ^ salt);
}

uint sampleCell(ivec2 p) {
    if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, uSize))) return STONE;
    ivec2 q = p + uInputShift;
    int lane = (q.x & 1) + (q.y & 1) * 2;
    return texelFetch(uState, q / 2, 0)[lane];
}

bool outside(ivec2 p) {
    return any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, uSize));
}

float lineDistance(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    return length(p - a - ab * clamp(dot(p - a, ab) / max(dot(ab, ab), 0.00001), 0.0, 1.0));
}

bool beam(vec2 p, vec2 a, vec2 b, float r) {
    return lineDistance(p, a, b) < r;
}

float square(float value) { return value * value; }

uint seedWorld(ivec2 p) {
    if (uScene == 2) return EMPTY;
    vec2 q = (vec2(p) + 0.5) / vec2(uSize);
    float x = q.x;
    float y = q.y;
    float grit = float(randomAt(p, 1u) & 255u) / 255.0;
    float bed = 0.105 + 0.019 * sin(23.0 * x) + 0.012 * sin(61.0 * x);
    if (y < bed) return STONE;

    if (uScene == 0) {
        float jag = 0.006 * sin(x * 131.0) + 0.0028 * sin(x * 303.0)
                  + 0.002 * sin(x * 507.0);
        float leftRim = 0.253 + 0.33 * exp(-x * 13.0)
                      + 0.103 * exp(-square((x - 0.389) * 35.0)) + jag;
        float leftUnderside = 0.158 + 0.23 * x + 0.024 * sin(x * 17.0) + jag;
        float rightRim = 0.207 + 0.55 * exp(-(1.0 - x) * 11.0)
                       + 0.218 * exp(-square((x - 0.570) * 31.0)) + jag;
        float furnace = 0.506 + 0.23 * exp(-(1.0 - x) * 13.0)
                       + 0.079 * exp(-square((x - 0.684) * 35.0)) + jag;
        float underside = 0.448 + 0.22 * exp(-(1.0 - x) * 13.0) + 0.025 * sin(19.0 * x) + jag;
        float side = 0.063 + 0.016 * sin(y * 17.0) + 0.012 * sin(y * 38.0);
        bool walls = x < side || x > 1.0 - 0.82 * side ||
                     (y > 0.961 + 0.016 * sin(x * 15.0) + 0.008 * sin(x * 57.0) &&
                      (x < 0.25 || x > 0.61));
        bool shelf = x < 0.409 + 0.004 * sin(y * 89.0) && y < leftRim && y > leftUnderside;
        bool magmaBed = x > 0.554 + 0.011 * sin(y * 28.0) + 0.005 * sin(y * 111.0) && y < rightRim;
        bool magmaShelf = x > 0.661 + 0.009 * sin(y * 40.0) && y < furnace && y > underside;
        bool columns = (x < 0.11 && y < 0.37) ||
                       beam(q, vec2(0.923, 0.267), vec2(0.993, 0.542), 0.026);
        if (walls || shelf || magmaBed || magmaShelf || columns) return STONE;
        if (abs(x - 0.206 - 0.003 * sin(y * 65.0)) < 0.006 + 0.002 * grit &&
            y > 0.346 && y < 0.925 && grit < 0.93) return WATER;
        if (abs(x - 0.761 + 0.003 * sin(y * 56.0)) < 0.007 + 0.002 * grit &&
            y > 0.59 && y < 0.947 && grit < 0.91) return LAVA;
        if (x < 0.398 && x > 0.09 && y > leftRim && y < 0.344) return WATER;
        if (x > 0.572 && y > rightRim && y < 0.382) return LAVA;
        if (x > 0.685 && y > furnace && y < 0.599) return LAVA;
        if (x < 0.50 && y < bed + 0.025 + max(0.0, 0.065 - abs(x - 0.26) * 0.65)) return SAND;
        if (x < 0.24 && y > leftRim && y < leftRim + 0.072 - 0.26 * x + grit * 0.005) return SAND;
        if (grit > 0.996 && x > 0.59 && x < 0.93 && y > 0.37 && y < 0.57) {
            return cell(FIRE, 8u + (uint(p.y) & 15u));
        }
        return EMPTY;
    }

    bool left = beam(q, vec2(0.075, 0.722), vec2(0.424, 0.525), 0.018);
    bool middle = beam(q, vec2(0.417, 0.296), vec2(0.747, 0.474), 0.017);
    bool right = beam(q, vec2(0.744, 0.715), vec2(0.929, 0.806), 0.014);
    bool sill = beam(q, vec2(0.391, 0.14), vec2(0.391, 0.37), 0.015)
             || beam(q, vec2(0.876, 0.14), vec2(0.876, 0.32), 0.015);
    if (left || middle || right || sill) return STONE;
    if (x < 0.39 && y < 0.193) return WATER;
    if (x > 0.407 && x < 0.864 && y < 0.24) return ACID;
    if (x > 0.894 && y < 0.177) return POWDER;
    if (x < 0.326 && x > 0.09 && y > 0.735 - (x - 0.075) * 0.56 &&
        y < 0.767 - (x - 0.075) * 0.56) return SAND;
    if (x > 0.775 && x < 0.899 && y > 0.75 + (x - 0.744) * 0.47 && y < 0.846) return WATER;
    return EMPTY;
}

bool solid(uint m) { return m == STONE || m == OBSIDIAN; }
bool liquid(uint m) { return m == WATER || m == LAVA || m == ACID; }

int density(uint m) {
    if (m == FIRE) return -3;
    if (m == STEAM) return -2;
    if (m == WATER) return 2;
    if (m == ACID) return 3;
    if (m == LAVA) return 4;
    if (m == POWDER) return 5;
    if (m == SAND) return 6;
    return 0;
}

bool drop(inout uint lower, inout uint upper) {
    uint a = kind(lower);
    uint b = kind(upper);
    if (solid(a) || solid(b) || density(b) <= density(a)) return false;
    uint copy = lower;
    lower = upper;
    upper = copy;
    return true;
}

void drift(inout uint a, inout uint b, bool rightward) {
    uint left = kind(a);
    uint right = kind(b);
    if (rightward && right == EMPTY && (liquid(left) || left == STEAM || left == FIRE)) {
        b = a;
        a = EMPTY;
    } else if (!rightward && left == EMPTY && (liquid(right) || right == STEAM || right == FIRE)) {
        a = b;
        b = EMPTY;
    }
}

void react(inout uint a, inout uint b, uint noise) {
    uint left = kind(a);
    uint right = kind(b);
    if (left == LAVA && right == WATER && (noise & 7u) < 3u) {
        a = OBSIDIAN;
        b = cell(STEAM, 75u + (noise & 31u));
    } else if (right == LAVA && left == WATER && (noise & 7u) < 3u) {
        b = OBSIDIAN;
        a = cell(STEAM, 75u + (noise & 31u));
    } else if (left == ACID && solid(right) && (noise & 31u) < 2u) {
        b = EMPTY;
        if ((noise & 256u) != 0u) a = EMPTY;
    } else if (right == ACID && solid(left) && (noise & 31u) < 2u) {
        a = EMPTY;
        if ((noise & 256u) != 0u) b = EMPTY;
    } else if (left == POWDER && (right == FIRE || right == LAVA)) {
        a = cell(FIRE, 18u + (noise & 23u));
    } else if (right == POWDER && (left == FIRE || left == LAVA)) {
        b = cell(FIRE, 18u + (noise & 23u));
    }
}

uint life(uint value) {
    uint m = kind(value);
    if (m != STEAM && m != FIRE) return value;
    uint remaining = age(value);
    return remaining <= 1u ? EMPTY : cell(m, remaining - 1u);
}

uint emit(uint value, ivec2 p) {
    if (kind(value) != EMPTY || uScene == 2 || !uEmit) return value;
    vec2 q = (vec2(p) + 0.5) / vec2(uSize);
    if (uScene == 0) {
        if (abs(q.y - 0.907) < 0.0023 && abs(q.x - 0.206 - 0.002 * sin(float(uTick) * 0.038)) < 0.009 &&
            (randomAt(p, uTick) & 7u) < 5u) return WATER;
        if (abs(q.y - 0.806) < 0.0023 && abs(q.x - 0.110) < 0.005 &&
            (randomAt(p, uTick) & 7u) < 2u) return SAND;
        if (abs(q.y - 0.929) < 0.0023 && abs(q.x - 0.761) < 0.009 &&
            (randomAt(p, uTick) & 7u) < 5u) return LAVA;
    } else {
        if (abs(q.y - 0.854) < 0.0023 && abs(q.x - 0.161) < 0.005 &&
            (randomAt(p, uTick) & 7u) < 3u) return SAND;
        if (abs(q.y - 0.910) < 0.0023 && abs(q.x - 0.840) < 0.006 &&
            (randomAt(p, uTick) & 7u) < 4u) return WATER;
    }
    return EMPTY;
}

uvec4 simulateBlock(ivec2 origin, uvec4 block) {
    if (all(equal(block, uvec4(EMPTY))) || all(equal(block, uvec4(STONE)))) return block;
    uint noise = randomAt(origin, uTick + 9207u);
    uint a = block.r;
    uint b = block.g;
    uint c = block.b;
    uint d = block.a;

    react(a, c, noise);
    react(b, d, noise >> 8u);
    react(a, b, noise >> 16u);
    react(c, d, noise >> 4u);
    bool movedLeft = drop(a, c);
    bool movedRight = drop(b, d);
    if (!movedLeft && !movedRight) {
        if ((noise & 1u) == 0u) {
            if (!drop(b, c)) drop(a, d);
        } else {
            if (!drop(a, d)) drop(b, c);
        }
        bool rightward = (noise & 4u) != 0u;
        drift(a, b, rightward);
        drift(c, d, rightward);
    }

    return uvec4(life(a), life(b), life(c), life(d));
}

uint paintCell(ivec2 p, uint value) {
    if (lineDistance(vec2(p), vec2(uFrom), vec2(uTo)) <= uRadius &&
        (uMaterial == EMPTY || uMaterial == STONE || (randomAt(p, uTick) & 15u) < 13u)) {
        return uMaterial;
    }
    return value;
}

void main() {
    ivec2 block = ivec2(gl_FragCoord.xy);
    ivec2 a = block * 2 - uOutputShift;
    ivec2 b = a + ivec2(1, 0);
    ivec2 c = a + ivec2(0, 1);
    ivec2 d = a + ivec2(1, 1);
    uvec4 value;
    if (uMode == 2) {
        value = uvec4(seedWorld(a), seedWorld(b), seedWorld(c), seedWorld(d));
    } else {
        value = uInputShift == uOutputShift
            ? texelFetch(uState, block, 0)
            : uvec4(sampleCell(a), sampleCell(b), sampleCell(c), sampleCell(d));
        if (uMode == 1) {
            value = uvec4(paintCell(a, value.r), paintCell(b, value.g),
                          paintCell(c, value.b), paintCell(d, value.a));
        } else {
            value = simulateBlock(a, value);
            if (uEmit && uScene != 2) {
                value = uvec4(emit(value.r, a), emit(value.g, b), emit(value.b, c), emit(value.a, d));
            }
        }
    }
    outState = uvec4(outside(a) ? STONE : value.r, outside(b) ? STONE : value.g,
                     outside(c) ? STONE : value.b, outside(d) ? STONE : value.a);
}
