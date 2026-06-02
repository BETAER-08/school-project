use macroquad::prelude::*;
use std::net::UdpSocket;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const GYRO_TRAIL_LEN: usize = 300;
const MAX_GYROS: usize = 4;

const VERTEX_SHADER: &str = "#version 100
precision highp float;
attribute vec3 position;
attribute vec2 texcoord;
varying vec2 uv;
uniform mat4 Model;
uniform mat4 Projection;
void main() {
    gl_Position = Projection * Model * vec4(position, 1.0);
    uv = texcoord;
}";

const FRAGMENT_SHADER: &str = "#version 100
precision highp float;
varying vec2 uv;

uniform float iTime;
uniform vec2  iResolution;
uniform vec3  iCamPos;
uniform float iSpinParam;
uniform float iRisco;
uniform float iRphPro;
uniform float iRphRet;

uniform vec3  iGyroPos0;  uniform vec3  iGyroAxis0;  uniform vec3  iGyroUp0;
uniform vec3  iGyroColor0; uniform float iGyroActive0;
uniform vec3  iGyroPos1;  uniform vec3  iGyroAxis1;  uniform vec3  iGyroUp1;
uniform vec3  iGyroColor1; uniform float iGyroActive1;
uniform vec3  iGyroPos2;  uniform vec3  iGyroAxis2;  uniform vec3  iGyroUp2;
uniform vec3  iGyroColor2; uniform float iGyroActive2;
uniform vec3  iGyroPos3;  uniform vec3  iGyroAxis3;  uniform vec3  iGyroUp3;
uniform vec3  iGyroColor3; uniform float iGyroActive3;

const float EPS = 0.0001;
const float RS  = 1.0;
const float PI  = 3.14159265;

float hash11(float p) {
    p = fract(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 stars(vec3 dir) {
    vec3 d   = normalize(dir);
    float s1 = hash21(d.xy * 100.0 + vec2(0.0, 0.3));
    float s2 = hash21(d.yz * 100.0 + vec2(1.7, 0.0));
    float s3 = hash21(d.xz * 80.0  + vec2(3.1, 2.2));
    float b1 = pow(max(0.0, s1 - 0.982) / 0.018, 3.0);
    float b2 = pow(max(0.0, s2 - 0.988) / 0.012, 3.0) * 0.6;
    float b3 = pow(max(0.0, s3 - 0.991) / 0.009, 3.0) * 0.3;
    float hue1 = hash21(d.xy * 37.0 + vec2(9.1, 1.0));
    float hue2 = hash21(d.yz * 29.0 + vec2(0.5, 7.3));
    vec3 c1 = mix(vec3(0.9, 0.95, 1.0), vec3(1.0, 0.85, 0.6), hue1);
    vec3 c2 = mix(vec3(0.7, 0.8,  1.0), vec3(1.0, 0.75, 0.5), hue2);
    return b1 * c1 * 4.0 + b2 * c2 * 2.5 + b3 * vec3(0.9, 0.9, 1.0) * 1.5;
}

vec3 get_acc(vec3 p, vec3 v, float h2) {
    float r   = length(p);
    float rs  = max(r, EPS);
    float r2  = rs * rs;
    float a2  = iSpinParam * iSpinParam;
    float cth2 = clamp(1.0 - (p.y * p.y) / max(r2, EPS), 0.0, 1.0);
    float sig  = max(r2 + a2 * cth2, EPS);
    float delt = max(r2 - RS * rs + a2, EPS);
    float fd   = 2.0 * iSpinParam * rs * r2 / max(sig * sig * delt, EPS);
    vec3  sch = (-1.5 * h2 * p) / max(r2 * r2 * rs, EPS);
    return sch + fd * cross(vec3(0.0, 1.0, 0.0), v);
}

float disk_luminosity(float rxz, float y, float angle, float ra) {
    float isco_r  = max(iRisco, 1.05);
    if (rxz < isco_r || rxz > 7.0) return 0.0;

    float H       = 0.06 * pow(max(rxz, 0.1), 1.0);
    float vert    = exp(-y * y / max(2.0 * H * H, EPS));
    if (vert < 0.01) return 0.0;

    float norm_r  = (rxz - isco_r) / max(7.0 - isco_r, EPS);
    float radial  = exp(-norm_r * 2.2) * (1.0 - exp(-norm_r * 8.0));
    radial        = pow(max(radial, 0.0), 0.6);

    float phi     = angle;
    float streak1 = pow(max(0.0, sin(phi * 3.0  - rxz * 5.0  + iTime * 8.0)  * 0.5 + 0.5), 3.0);
    float streak2 = pow(max(0.0, sin(phi * 7.0  - rxz * 11.0 + iTime * 13.0) * 0.5 + 0.5), 5.0);
    float streak3 = pow(max(0.0, sin(phi * 11.0 - rxz * 17.0 + iTime * 20.0) * 0.5 + 0.5), 7.0);
    float n1      = hash21(vec2(rxz * 2.3, phi * 0.7));
    float n2      = hash21(vec2(rxz * 5.1, phi * 1.3 + 0.5));
    float noise   = n1 * 0.6 + n2 * 0.4;

    float filament = streak1 * 0.5 + streak2 * 0.35 + streak3 * 0.15;
    filament       = mix(filament, 1.0, noise * 0.15);

    float inner_glow = 1.0 / max(pow(rxz - isco_r * 0.95, 1.2), EPS);
    inner_glow       = clamp(inner_glow * 0.4, 0.0, 3.0);

    return (radial * filament + inner_glow * 0.3) * vert;
}

vec3 disk_color_plasma(float rxz, float doppler_factor, float grav_factor) {
    float isco_r  = max(iRisco, 1.05);
    float temp_t  = 1.0 - clamp((rxz - isco_r) / max(5.0 - isco_r, EPS), 0.0, 1.0);
    temp_t        = pow(temp_t, 0.5);

    float d_shift = clamp((doppler_factor - 0.5) / 1.5, -1.0, 1.0);

    vec3 hot_white  = vec3(1.0,  0.97, 0.88);
    vec3 gold       = vec3(1.0,  0.72, 0.18);
    vec3 orange     = vec3(1.0,  0.42, 0.05);
    vec3 deep_red   = vec3(0.7,  0.08, 0.01);
    vec3 blue_shift = vec3(0.85, 0.93, 1.0);

    vec3 base;
    if (temp_t > 0.75) {
        base = mix(gold, hot_white, (temp_t - 0.75) * 4.0);
    } else if (temp_t > 0.4) {
        base = mix(orange, gold, (temp_t - 0.4) / 0.35);
    } else {
        base = mix(deep_red, orange, temp_t / 0.4);
    }

    float blue_t = clamp(d_shift * grav_factor * 1.5, 0.0, 1.0);
    float red_t  = clamp(-d_shift * 0.6, 0.0, 1.0);
    base = mix(base, blue_shift, blue_t * 0.4);
    base = mix(base, deep_red,   red_t  * 0.25);

    return base;
}

float seg_dist(vec3 p, vec3 a, vec3 b) {
    vec3  ab = b - a;
    float tt = clamp(dot(p - a, ab) / max(dot(ab, ab), EPS), 0.0, 1.0);
    return length(p - (a + ab * tt));
}

void render_one_gyro(inout vec3 gyroCol, vec3 pos, vec3 gpos, vec3 gaxis, vec3 gup, vec3 gcol, float gactive) {
    if (gactive < 0.5) return;
    vec3  ga  = gpos;
    vec3  gb  = gpos + normalize(gaxis) * 1.1;
    float dga = seg_dist(pos, ga, gb);
    gyroCol  += gcol * smoothstep(0.10, 0.0, dga) * 2.2;

    vec3  gua = gpos;
    vec3  gub = gpos + normalize(gup) * 1.1;
    float dgu = seg_dist(pos, gua, gub);
    gyroCol  += mix(gcol, vec3(1.0, 0.7, 0.3), 0.5) * smoothstep(0.10, 0.0, dgu) * 1.8;

    float gr   = length(pos - gpos);
    vec3  rax1 = normalize(gaxis);
    float al1  = dot(pos - gpos, rax1);
    float rr1  = length((pos - gpos) - rax1 * al1);
    float rg1  = smoothstep(0.055, 0.0, abs(rr1 - 0.5)) * smoothstep(0.11, 0.0, abs(al1));
    gyroCol   += gcol * rg1 * 1.6;

    vec3  rax2 = normalize(gup);
    float al2  = dot(pos - gpos, rax2);
    float rr2  = length((pos - gpos) - rax2 * al2);
    float rg2  = smoothstep(0.055, 0.0, abs(rr2 - 0.5)) * smoothstep(0.11, 0.0, abs(al2));
    gyroCol   += mix(gcol, vec3(1.0, 0.7, 0.3), 0.5) * rg2 * 1.4;

    float sph  = smoothstep(0.30, 0.24, gr);
    gyroCol   += gcol * 0.35 * sph * 1.0;
}

void main() {
    vec2 fc = (uv - 0.5) * 2.0;
    fc.y    = -fc.y;
    fc.x   *= iResolution.x / max(iResolution.y, 1.0);

    vec3 ro = iCamPos;
    vec3 ww = normalize(-ro);
    vec3 uu = normalize(cross(ww, vec3(0.0, 1.0, 0.0)));
    vec3 vv = normalize(cross(uu, ww));
    vec3 rd = normalize(fc.x * uu + fc.y * vv + 1.5 * ww);

    vec3  gridCol = vec3(0.0);
    float tg      = 0.0;
    for (int gi = 0; gi < 250; gi++) {
        vec3  pg  = ro + rd * tg;
        float rxg = length(pg.xz);
        float wy  = -2.2 - 9.0 / (rxg * 0.45 + 1.0);
        float dg  = abs(pg.y - wy);
        if (dg < 0.055) {
            float gx = smoothstep(0.91, 1.0, abs(sin(pg.x * 2.2)));
            float gz = smoothstep(0.91, 1.0, abs(sin(pg.z * 2.2)));
            float fo = 1.0 / (length(pg) * 0.013 + 1.0);
            float gv = max(gx, gz);
            gridCol  = mix(vec3(0.0, 0.15, 0.8), vec3(0.05, 0.45, 1.0), gv) * gv * fo * 1.1;
            break;
        }
        tg += max(dg * 0.38, 0.018);
        if (tg > 90.0) break;
    }

    vec3  pos     = ro;
    vec3  vel     = rd;
    vec3  cv      = cross(pos, vel);
    float h2      = dot(cv, cv);
    bool  hitBH   = false;
    bool  escaped = false;
    vec3  accCol  = vec3(0.0);
    vec3  haloCol = vec3(0.0);
    vec3  ergoCol = vec3(0.0);
    vec3  gyroCol = vec3(0.0);
    float shadow_r = 0.0;

    for (int i = 0; i < 1500; i++) {
        float r = length(pos);
        if (r < RS * 1.01) { hitBH = true; break; }
        if (r > 110.0)     { escaped = true; break; }

        float cdt = 0.022 * clamp(r * 0.32, 0.12, 3.2);

        vec3 k1v = get_acc(pos,           vel,           h2) * cdt;
        vec3 k1p = vel * cdt;
        vec3 k2v = get_acc(pos+k1p*0.5,   vel+k1v*0.5,   h2) * cdt;
        vec3 k2p = (vel + k1v * 0.5) * cdt;
        vec3 k3v = get_acc(pos+k2p*0.5,   vel+k2v*0.5,   h2) * cdt;
        vec3 k3p = (vel + k2v * 0.5) * cdt;
        vec3 k4v = get_acc(pos+k3p,       vel+k3v,       h2) * cdt;
        vec3 k4p = (vel + k3v) * cdt;
        pos += (k1p + 2.0*k2p + 2.0*k3p + k4p) / 6.0;
        vel += (k1v + 2.0*k2v + 2.0*k3v + k4v) / 6.0;

        float ra  = length(pos);
        float rxz = length(pos.xz);
        float ang  = atan(pos.z, pos.x);

        float ph_pro = smoothstep(0.10, 0.0, abs(ra - iRphPro));
        float ph_ret = smoothstep(0.10, 0.0, abs(ra - iRphRet));
        haloCol += vec3(1.0, 0.82, 0.3) * ph_pro * 0.18;
        if (iSpinParam > 0.01) {
            haloCol += vec3(1.0, 0.70, 0.2) * ph_ret * 0.14;
        }

        float a2   = iSpinParam * iSpinParam;
        float cth  = clamp(pos.y / max(ra, EPS), -1.0, 1.0);
        float r_eg = 0.5 * (RS + sqrt(max(RS*RS - 4.0*a2*cth*cth, 0.0)));
        float eg   = smoothstep(0.06, 0.0, abs(ra - r_eg));
        if (iSpinParam > 0.01) {
            ergoCol += vec3(0.9, 0.5, 0.0) * eg * 0.12;
        }

        float lum = disk_luminosity(rxz, pos.y, ang, ra);
        if (lum > 0.0) {
            vec3  vorb = normalize(vec3(-pos.z, 0.0, pos.x));
            float beta = clamp(sqrt(RS / max(2.0 * rxz, EPS)) * 0.98, 0.0, 0.95);
            float cdop = dot(normalize(vel), vorb);
            float dopf = sqrt(max(1.0 - beta*beta, 0.0)) / max(1.0 - beta*cdop, EPS);
            float grf  = sqrt(max(1.0 - RS / max(ra, RS * 1.001), 0.0));
            float beam = pow(max(dopf, 0.0), 4.0);
            vec3  col  = disk_color_plasma(rxz, dopf, grf);
            accCol    += col * lum * beam * cdt * 22.0;
        }

        render_one_gyro(gyroCol, pos, iGyroPos0, iGyroAxis0, iGyroUp0, iGyroColor0, iGyroActive0);
        render_one_gyro(gyroCol, pos, iGyroPos1, iGyroAxis1, iGyroUp1, iGyroColor1, iGyroActive1);
        render_one_gyro(gyroCol, pos, iGyroPos2, iGyroAxis2, iGyroUp2, iGyroColor2, iGyroActive2);
        render_one_gyro(gyroCol, pos, iGyroPos3, iGyroAxis3, iGyroUp3, iGyroColor3, iGyroActive3);
    }

    vec3 bgCol = vec3(0.0);
    if (escaped) {
        bgCol = stars(normalize(pos));
    }

    vec3 totalLight = accCol + haloCol + ergoCol;

    vec3 finalCol;
    if (hitBH) {
        finalCol = vec3(0.0);
    } else {
        float bloom = dot(totalLight, vec3(0.299, 0.587, 0.114));
        vec3  bloom_col = totalLight * 0.15 / max(bloom * 0.5 + 0.1, EPS);
        finalCol  = bgCol + gridCol + totalLight + bloom_col * 0.3;
    }

    finalCol += gyroCol;

    float lum_out = dot(finalCol, vec3(0.299, 0.587, 0.114));
    finalCol      = finalCol / (finalCol * 0.7 + vec3(0.9));
    finalCol      = pow(clamp(finalCol, 0.0, 1.0), vec3(1.0 / 2.2));
    gl_FragColor  = vec4(finalCol, 1.0);
}";

struct UdpSender {
    socket:        UdpSocket,
    target:        &'static str,
    last_send:     Instant,
    interval:      Duration,
}

impl UdpSender {
    fn new(target: &'static str, hz: u64) -> Option<Self> {
        let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
        socket.set_nonblocking(true).ok()?;
        Some(Self {
            socket,
            target,
            last_send: Instant::now(),
            interval:  Duration::from_micros(1_000_000 / hz),
        })
    }

    fn try_send(&mut self, state: &SimState) {
        if self.last_send.elapsed() < self.interval { return; }
        self.last_send = Instant::now();
        let payload = build_json(state);
        let _ = self.socket.send_to(payload.as_bytes(), self.target);
    }
}

fn build_json(state: &SimState) -> String {
    let mut gyro_arr = String::from("[");
    for (i, g) in state.gyros.iter().enumerate() {
        if i > 0 { gyro_arr.push(','); }
        gyro_arr.push_str(&format!(
            "{{\"id\":{},\"omega\":{:.6},\"phi\":{:.4},\"cone\":{:.6},\
             \"axis\":[{:.6},{:.6},{:.6}],\
             \"pos\":[{:.4},{:.4},{:.4}],\
             \"active\":{},\
             \"energy_err\":{:.6e},\"ortho_err\":{:.6e}}}",
            i,
            g.omega_mag, g.angle_deg, g.cone_angle,
            g.axis[0], g.axis[1], g.axis[2],
            g.pos[0],  g.pos[1],  g.pos[2],
            g.active,
            state.energy_error, state.ortho_error,
        ));
    }
    gyro_arr.push(']');
    format!(
        "{{\"t\":{:.4},\"spin\":{:.4},\"r_isco\":{:.4},\
          \"h2_err\":{:.6e},\"energy_err\":{:.6e},\"ortho_err\":{:.6e},\
          \"gyros\":{}}}",
        state.sim_time, state.a_spin, state.r_isco,
        state.h2_error, state.energy_error, state.ortho_error,
        gyro_arr,
    )
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
}
fn length3(a: [f64; 3]) -> f64 {
    (a[0]*a[0]+a[1]*a[1]+a[2]*a[2]).sqrt()
}
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let l = length3(a).max(1e-15);
    [a[0]/l, a[1]/l, a[2]/l]
}
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] { [a[0]*s, a[1]*s, a[2]*s] }
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[0]+b[0], a[1]+b[1], a[2]+b[2]] }
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[0]-b[0], a[1]-b[1], a[2]-b[2]] }

fn dot3f(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
}
fn cross3f(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
}
fn length3f(a: [f32; 3]) -> f32 {
    (a[0]*a[0]+a[1]*a[1]+a[2]*a[2]).sqrt()
}
fn normalize3f(a: [f32; 3]) -> [f32; 3] {
    let l = length3f(a).max(1e-12);
    [a[0]/l, a[1]/l, a[2]/l]
}

fn to_f32_3(v: [f64; 3]) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

struct GyroState {
    pos:         [f64; 3],
    axis:        [f64; 3],
    up:          [f64; 3],
    angle_deg:   f64,
    omega_mag:   f64,
    cone_angle:  f64,
    trail:       Vec<[f64; 3]>,
    trail_head:  usize,
    trail_count: usize,
    color:       (f32, f32, f32),
    active:      bool,
}

impl GyroState {
    fn new(pos: [f64; 3], axis: [f64; 3], color: (f32, f32, f32)) -> Self {
        Self {
            pos,
            axis: normalize3(axis),
            up: normalize3([0.0, -0.2, 1.0]),
            angle_deg: 0.0,
            omega_mag: 0.0,
            cone_angle: 0.0,
            trail: vec![[0.0f64; 3]; GYRO_TRAIL_LEN],
            trail_head: 0,
            trail_count: 0,
            color,
            active: true,
        }
    }
}

struct SimState {
    a_spin:       f64,
    rs:           f64,
    r_isco:       f64,
    r_ergo:       f64,
    r_ph_pro:     f64,
    r_ph_ret:     f64,
    h2_error:     f64,
    h2_initial:   f64,
    time_scale:   f64,
    paused:       bool,
    sim_time:     f64,
    gyros:        Vec<GyroState>,
    active_gyro:  usize,
    energy_error: f64,
    ortho_error:  f64,
}

impl SimState {
    fn new() -> Self {
        let gyros = vec![
            GyroState::new([4.5, 0.0, 0.0], [0.3, 1.0, 0.2], (0.0, 1.0, 0.38)),
            GyroState::new([6.0, 0.0, 0.0], [0.1, 1.0, 0.4], (1.0, 0.45, 0.0)),
            GyroState::new([3.5, 0.5, 0.5], [0.5, 0.8, 0.1], (0.3, 0.7, 1.0)),
            GyroState::new([8.0, 0.0, 0.0], [0.0, 1.0, 0.0], (0.9, 0.2, 0.6)),
        ];
        let mut s = Self {
            a_spin:       0.9,
            rs:           1.0,
            r_isco:       3.0,
            r_ergo:       1.0,
            r_ph_pro:     1.5,
            r_ph_ret:     1.5,
            h2_error:     0.0,
            h2_initial:   0.0,
            time_scale:   5.0,
            paused:       false,
            sim_time:     0.0,
            gyros,
            active_gyro:  0,
            energy_error: 0.0,
            ortho_error:  0.0,
        };
        refresh_derived(&mut s);
        s
    }
}

fn isco_radius(rs: f64, a_spin: f64) -> f64 {
    let m = rs / 2.0;
    if m < 1e-15 { return rs; }
    let chi  = (a_spin / m).clamp(-0.998, 0.998);
    let chi2 = chi * chi;
    let cf   = (1.0 - chi2).abs().powf(1.0/3.0);
    let cp   = (1.0 + chi).abs().powf(1.0/3.0);
    let cm   = (1.0 - chi).abs().powf(1.0/3.0);
    let z1   = 1.0 + cf * (cp + cm);
    let z2   = (3.0*chi2 + z1*z1).sqrt();
    let inn  = ((3.0-z1)*(3.0+z1+2.0*z2)).abs().sqrt();
    (m * (3.0 + z2 - chi.signum() * inn)).max(rs)
}

fn photon_sphere_radii(rs: f64, a_spin: f64) -> (f64, f64) {
    let m = rs / 2.0;
    if m < 1e-15 { return (1.5, 1.5); }
    let chi   = (a_spin / m).clamp(-0.998, 0.998);
    let r_pro = 2.0 * m * (1.0 + ((2.0/3.0) * (-chi).acos()).cos());
    let r_ret = 2.0 * m * (1.0 + ((2.0/3.0) *   chi.acos()).cos());
    (r_pro, r_ret)
}

fn refresh_derived(state: &mut SimState) {
    state.r_isco = isco_radius(state.rs, state.a_spin);
    state.r_ergo = state.rs;
    let (pro, ret) = photon_sphere_radii(state.rs, state.a_spin);
    state.r_ph_pro = pro;
    state.r_ph_ret = ret;
}

fn lense_thirring_step(state: &mut SimState, dt: f64) {
    if dt.abs() < 1e-15 { return; }
    let m  = state.rs / 2.0;
    let jv = [0.0f64, state.a_spin * m, 0.0];
    let pi64 = std::f64::consts::PI;

    for g in state.gyros.iter_mut() {
        if !g.active { continue; }
        let r = length3(g.pos);
        if r < state.rs * 1.01 { continue; }
        let r3 = r * r * r;
        let rh = [g.pos[0]/r, g.pos[1]/r, g.pos[2]/r];
        let jdr = dot3(jv, rh);
        let omega = [
            (3.0*jdr*rh[0] - jv[0]) / r3,
            (3.0*jdr*rh[1] - jv[1]) / r3,
            (3.0*jdr*rh[2] - jv[2]) / r3,
        ];

        let f_axis = |s: [f64; 3]| cross3(omega, s);

        let ak1 = f_axis(g.axis);
        let ak2 = f_axis(add3(g.axis, scale3(ak1, dt * 0.5)));
        let ak3 = f_axis(add3(g.axis, scale3(ak2, dt * 0.5)));
        let ak4 = f_axis(add3(g.axis, scale3(ak3, dt)));
        let new_axis = normalize3(add3(g.axis,
                                       scale3(add3(add3(ak1, scale3(ak2, 2.0)),
                                                   add3(scale3(ak3, 2.0), ak4)), dt / 6.0)));

        let uk1 = f_axis(g.up);
        let uk2 = f_axis(add3(g.up, scale3(uk1, dt * 0.5)));
        let uk3 = f_axis(add3(g.up, scale3(uk2, dt * 0.5)));
        let uk4 = f_axis(add3(g.up, scale3(uk3, dt)));
        let new_up_raw = add3(g.up,
                              scale3(add3(add3(uk1, scale3(uk2, 2.0)),
                                          add3(scale3(uk3, 2.0), uk4)), dt / 6.0));

        let proj_coeff = dot3(new_up_raw, new_axis);
        let ortho_up = normalize3(add3(new_up_raw, scale3(new_axis, -proj_coeff)));

        g.axis = new_axis;
        g.up   = ortho_up;
        g.omega_mag = length3(omega);
        g.angle_deg = (g.angle_deg + g.omega_mag * dt * 180.0 / pi64).rem_euclid(360.0);

        let j_hat = normalize3(jv);
        g.cone_angle = dot3(g.axis, j_hat).clamp(-1.0, 1.0).acos();

        let tip = add3(g.pos, g.axis);
        g.trail[g.trail_head] = tip;
        g.trail_head  = (g.trail_head + 1) % GYRO_TRAIL_LEN;
        g.trail_count = (g.trail_count + 1).min(GYRO_TRAIL_LEN);
    }

    let ag = state.active_gyro.min(state.gyros.len().saturating_sub(1));
    state.energy_error = (length3(state.gyros[ag].axis) - 1.0).abs();
    state.ortho_error  = dot3(state.gyros[ag].axis, state.gyros[ag].up).abs();
}

fn h2_value(pos: [f64; 3], vel: [f64; 3]) -> f64 {
    let c = cross3(pos, vel);
    dot3(c, c)
}

fn reset_state(state: &mut SimState) {
    state.a_spin       = 0.9;
    state.rs           = 1.0;
    state.h2_error     = 0.0;
    state.h2_initial   = 0.0;
    state.time_scale   = 5.0;
    state.paused       = false;
    state.sim_time     = 0.0;
    state.energy_error = 0.0;
    state.ortho_error  = 0.0;
    state.active_gyro  = 0;
    state.gyros = vec![
        GyroState::new([4.5, 0.0, 0.0], [0.3, 1.0, 0.2], (0.0, 1.0, 0.38)),
        GyroState::new([6.0, 0.0, 0.0], [0.1, 1.0, 0.4], (1.0, 0.45, 0.0)),
        GyroState::new([3.5, 0.5, 0.5], [0.5, 0.8, 0.1], (0.3, 0.7, 1.0)),
        GyroState::new([8.0, 0.0, 0.0], [0.0, 1.0, 0.0], (0.9, 0.2, 0.6)),
    ];
    refresh_derived(state);
}

fn handle_input(
    state:      &mut SimState,
    yaw:        &mut f32,
    pitch:      &mut f32,
    radius:     &mut f32,
    last_mouse: &mut (f32, f32),
) {
    let mouse = mouse_position();
    let dx    = mouse.0 - last_mouse.0;
    let dy    = mouse.1 - last_mouse.1;
    *last_mouse = mouse;

    if is_mouse_button_down(MouseButton::Left) {
        *yaw   -= dx * 0.005;
        *pitch += dy * 0.005;
        *pitch  = pitch.clamp(-1.4, 1.4);
    }
    let (_, wy) = mouse_wheel();
    if wy != 0.0 {
        *radius -= wy * 0.5;
        *radius  = radius.clamp(3.0, 80.0);
    }

    if is_key_pressed(KeyCode::Space) { state.paused = !state.paused; }
    if is_key_down(KeyCode::Up) {
        state.a_spin = (state.a_spin + 0.005).min(0.998);
        refresh_derived(state);
    }
    if is_key_down(KeyCode::Down) {
        state.a_spin = (state.a_spin - 0.005).max(0.0);
        refresh_derived(state);
    }
    let min_r = state.r_isco + 0.2;
    if is_key_down(KeyCode::Left) {
        let ag = state.active_gyro;
        state.gyros[ag].pos[0] = (state.gyros[ag].pos[0] - 0.05).max(-12.0).max(min_r);
    }
    if is_key_down(KeyCode::Right) {
        let ag = state.active_gyro;
        state.gyros[ag].pos[0] = (state.gyros[ag].pos[0] + 0.05).min(12.0);
    }
    if is_key_pressed(KeyCode::Equal) { state.time_scale = (state.time_scale * 2.0).min(64.0); }
    if is_key_pressed(KeyCode::Minus) { state.time_scale = (state.time_scale * 0.5).max(0.125); }
    if is_key_pressed(KeyCode::R)     { reset_state(state); }

    if is_key_pressed(KeyCode::Key1) { state.active_gyro = 0; }
    if is_key_pressed(KeyCode::Key2) { state.active_gyro = 1; }
    if is_key_pressed(KeyCode::Key3) { state.active_gyro = 2; }
    if is_key_pressed(KeyCode::Key4) { state.active_gyro = 3; }
    if is_key_pressed(KeyCode::Tab)  { state.active_gyro = (state.active_gyro + 1) % MAX_GYROS; }
    if is_key_pressed(KeyCode::T) {
        let ag = state.active_gyro;
        state.gyros[ag].active = !state.gyros[ag].active;
    }
}

fn draw_panel(x: f32, y: f32, w: f32, h: f32) {
    draw_rectangle(x - 8.0, y - 18.0, w, h, Color::new(0.0, 0.0, 0.0, 0.80));
    draw_rectangle_lines(x - 8.0, y - 18.0, w, h, 1.0, Color::new(0.9, 0.6, 0.1, 0.45));
}

fn draw_hud(state: &SimState, camera_radius: f32) {
    let m          = state.rs / 2.0;
    let spin_ratio = if m > 1e-12 { state.a_spin / m } else { 0.0 };
    let x          = 18.0;
    let sz         = 17.0;
    let sp         = 21.5;
    let gold       = Color::new(1.0, 0.82, 0.25, 1.0);
    let lo         = Color::new(0.9, 0.75, 0.4, 1.0);

    let rows: &[(&str, String, Color)] = &[
        ("Spin  a/M",   format!("{:.3}",       spin_ratio),           gold),
        ("ISCO  r",     format!("{:.3} rs",     state.r_isco),         gold),
        ("Ph.Sph +",    format!("{:.3} rs",     state.r_ph_pro),       gold),
        ("Ph.Sph -",    format!("{:.3} rs",     state.r_ph_ret),       gold),
        ("TimeScale",   format!("{:.2}x",       state.time_scale),     lo),
        ("SimTime",     format!("{:.1} s",      state.sim_time),       lo),
        ("h2  err",     format!("{:.2e}",       state.h2_error),       YELLOW),
        ("|S|-1",       format!("{:.2e}",       state.energy_error),   YELLOW),
        ("S . U",       format!("{:.2e}",       state.ortho_error),    YELLOW),
        ("Camera r",    format!("{:.1}",        camera_radius),        lo),
        ("Status",
         if state.paused { "PAUSED".into() } else { "LIVE".into() },
         if state.paused { RED } else { Color::new(0.4, 1.0, 0.4, 1.0) }),
    ];

    let gyro_rows = MAX_GYROS;
    let panel_h = sp * (rows.len() + gyro_rows + 1) as f32 + 18.0;
    draw_panel(x, 30.0, 380.0, panel_h);

    for (i, (label, val, col)) in rows.iter().enumerate() {
        draw_text(
            &format!("{:<11}: {}", label, val),
            x, 32.0 + sp * i as f32, sz, *col,
        );
    }

    let gy = 32.0 + sp * rows.len() as f32 + 8.0;
    draw_text(
        "Gyro  r(rs)   Omega_LT     phi(deg) cone(deg)",
        x, gy, 14.0, Color::new(0.85, 0.72, 0.3, 1.0),
    );
    for (gi, g) in state.gyros.iter().enumerate() {
        let is_sel = gi == state.active_gyro;
        let col = if !g.active {
            Color::new(0.5, 0.5, 0.5, 0.6)
        } else if is_sel {
            gold
        } else {
            Color::new(g.color.0, g.color.1, g.color.2, 1.0)
        };
        let status = if g.active { "ON" } else { "OFF" };
        let sel_mark = if is_sel { ">" } else { " " };
        let r_val = length3(g.pos);
        draw_text(
            &format!("{}[{}] {:5.2}  {:9.3e}  {:7.2}  {:6.2}  {}",
                     sel_mark, gi + 1, r_val, g.omega_mag,
                     g.angle_deg, g.cone_angle.to_degrees(), status),
            x, gy + sp * (gi + 1) as f32, 14.0, col,
        );
    }

    draw_rectangle(
        0.0, screen_height() - 28.0, screen_width(), 28.0,
        Color::new(0.0, 0.0, 0.0, 0.80),
    );
    draw_line(
        0.0, screen_height() - 28.0,
        screen_width(), screen_height() - 28.0,
        1.0, Color::new(0.9, 0.6, 0.1, 0.4),
    );
    draw_text(
        "[Up/Dn] Spin [Lt/Rt] Gyro pos [+/-] Speed [Spc] Pause [R] Reset [1-4/Tab] Select [T] Toggle",
        10.0, screen_height() - 9.0, 14.0,
        Color::new(0.85, 0.75, 0.5, 1.0),
    );
}

fn draw_legend() {
    let sw  = screen_width();
    let sh  = screen_height();
    let w   = 230.0;
    let h   = 185.0;
    let x   = sw - w - 14.0;
    let y0  = sh - h - 36.0;
    let sz  = 13.5;
    let sp  = 20.5;

    draw_rectangle(x-8.0, y0-18.0, w+16.0, h+22.0, Color::new(0.0, 0.0, 0.0, 0.80));
    draw_rectangle_lines(x-8.0, y0-18.0, w+16.0, h+22.0, 1.0,
                         Color::new(0.9, 0.6, 0.1, 0.45));

    let entries: &[(&str, Color)] = &[
        ("Gold ring : Photon sphere",     Color::new(1.0,  0.82, 0.3,  1.0)),
        ("Amber     : Ergosphere",        Color::new(0.9,  0.5,  0.0,  1.0)),
        ("Gold>White: Hot inner disk",    Color::new(1.0,  0.9,  0.7,  1.0)),
        ("Deep red  : Outer/redshifted",  Color::new(0.8,  0.1,  0.01, 1.0)),
        ("Green[1]  : Gyro 1",           Color::new(0.0,  1.0,  0.38, 1.0)),
        ("Orange[2] : Gyro 2",           Color::new(1.0,  0.45, 0.0,  1.0)),
        ("Blue[3]   : Gyro 3",           Color::new(0.3,  0.7,  1.0,  1.0)),
        ("Pink[4]   : Gyro 4",           Color::new(0.9,  0.2,  0.6,  1.0)),
        ("Black core: Event horizon",     Color::new(0.5,  0.5,  0.5,  1.0)),
    ];

    for (i, (label, col)) in entries.iter().enumerate() {
        draw_text(label, x, y0 + sp * i as f32, sz, *col);
    }
}

fn draw_gyro_panel(state: &SimState) {
    let sw    = screen_width();
    let pw    = 240.0f32;
    let ph    = 240.0f32;
    let px    = (sw - pw) * 0.5;
    let py    = 8.0f32;
    let cx    = px + pw * 0.5;
    let cy    = py + ph * 0.5;
    let rs    = 68.0f32;
    let pi    = std::f32::consts::PI;
    let t     = state.sim_time as f32;
    let gold  = Color::new(0.95, 0.75, 0.15, 1.0);

    draw_rectangle(px - 10.0, py - 10.0, pw + 20.0, ph + 20.0,
                   Color::new(0.0, 0.0, 0.0, 0.90));
    draw_rectangle_lines(px - 10.0, py - 10.0, pw + 20.0, ph + 20.0, 1.5,
                         Color::new(0.9, 0.6, 0.1, 0.6));

    let proj = |v: [f32; 3]| -> (f32, f32) {
        (cx + v[0] * rs, cy - (v[1] * rs * 0.85 + v[2] * rs * 0.42))
    };

    let n_lat = 6usize;
    let n_seg = 48usize;
    for li in 1..n_lat {
        let lat   = pi * li as f32 / n_lat as f32 - pi * 0.5;
        let cos_l = lat.cos();
        let sin_l = lat.sin();
        for si in 0..n_seg {
            let a0 = 2.0 * pi * si as f32 / n_seg as f32 + t * 0.4;
            let a1 = 2.0 * pi * (si + 1) as f32 / n_seg as f32 + t * 0.4;
            let (ax, ay) = proj([a0.cos() * cos_l, sin_l, a0.sin() * cos_l]);
            let (bx, by) = proj([a1.cos() * cos_l, sin_l, a1.sin() * cos_l]);
            let depth = (a0 + t * 0.4).cos() * cos_l;
            let alpha = (depth * 0.3 + 0.22).clamp(0.05, 0.45);
            draw_line(ax, ay, bx, by, 0.9,
                      Color::new(0.15, 0.45, 0.95, alpha));
        }
    }
    let n_mer = 9usize;
    for mi in 0..n_mer {
        let lon = 2.0 * pi * mi as f32 / n_mer as f32 + t * 0.4;
        for si in 0..n_seg {
            let lat0 = pi * si as f32 / n_seg as f32 - pi * 0.5;
            let lat1 = pi * (si + 1) as f32 / n_seg as f32 - pi * 0.5;
            let (ax, ay) = proj([lon.cos()*lat0.cos(), lat0.sin(), lon.sin()*lat0.cos()]);
            let (bx, by) = proj([lon.cos()*lat1.cos(), lat1.sin(), lon.sin()*lat1.cos()]);
            let depth = lon.cos();
            let alpha = (depth * 0.25 + 0.18).clamp(0.04, 0.38);
            draw_line(ax, ay, bx, by, 0.9,
                      Color::new(0.15, 0.45, 0.95, alpha));
        }
    }

    let j_hat = [0.0f32, 1.0, 0.0];
    let j_tip = proj(j_hat);
    draw_line(cx, cy, j_tip.0, j_tip.1, 1.4,
              Color::new(0.55, 0.55, 1.0, 0.65));
    draw_circle(j_tip.0, j_tip.1, 3.8, Color::new(0.5, 0.5, 1.0, 0.95));
    draw_text("J", j_tip.0 + 5.0, j_tip.1 - 3.0, 12.0,
              Color::new(0.6, 0.6, 1.0, 1.0));

    for (gi, g) in state.gyros.iter().enumerate() {
        if !g.active { continue; }
        let gcol = Color::new(g.color.0, g.color.1, g.color.2, 1.0);
        let gcol_dim = Color::new(g.color.0 * 0.6 + 0.3, g.color.1 * 0.6 + 0.2, g.color.2 * 0.5, 0.8);
        let is_sel = gi == state.active_gyro;
        let axis_f32 = to_f32_3(g.axis);
        let up_f32 = to_f32_3(g.up);

        let cone_a = g.cone_angle as f32;
        if cone_a > 0.01 && cone_a < pi - 0.01 {
            let sin_c = cone_a.sin();
            let cos_c = cone_a.cos();
            let perp_j = {
                let ax_v = [1.0f32, 0.0, 0.0];
                let d = dot3f(j_hat, ax_v).abs();
                if d < 0.9 { normalize3f(cross3f(j_hat, ax_v)) }
                else       { normalize3f(cross3f(j_hat, [0.0, 0.0, 1.0])) }
            };
            let perp_j2 = normalize3f(cross3f(j_hat, perp_j));
            let n_c = 60usize;
            for ci in 0..n_c {
                let a0 = 2.0 * pi * ci as f32 / n_c as f32;
                let a1 = 2.0 * pi * (ci + 1) as f32 / n_c as f32;
                let c0 = [
                    j_hat[0]*cos_c + (perp_j[0]*a0.cos() + perp_j2[0]*a0.sin())*sin_c,
                    j_hat[1]*cos_c + (perp_j[1]*a0.cos() + perp_j2[1]*a0.sin())*sin_c,
                    j_hat[2]*cos_c + (perp_j[2]*a0.cos() + perp_j2[2]*a0.sin())*sin_c,
                ];
                let c1 = [
                    j_hat[0]*cos_c + (perp_j[0]*a1.cos() + perp_j2[0]*a1.sin())*sin_c,
                    j_hat[1]*cos_c + (perp_j[1]*a1.cos() + perp_j2[1]*a1.sin())*sin_c,
                    j_hat[2]*cos_c + (perp_j[2]*a1.cos() + perp_j2[2]*a1.sin())*sin_c,
                ];
                let (ax2, ay2) = proj(c0);
                let (bx2, by2) = proj(c1);
                draw_line(ax2, ay2, bx2, by2, 1.0,
                          Color::new(g.color.0, g.color.1, g.color.2, 0.35));
            }
        }

        let n_trail = g.trail_count.min(GYRO_TRAIL_LEN);
        if n_trail >= 2 {
            let gpos_f32 = to_f32_3(g.pos);
            let is_full = g.trail_count >= GYRO_TRAIL_LEN;
            let draw_to = if is_full { n_trail } else { n_trail - 1 };
            for i in 0..draw_to {
                let ia = (g.trail_head + GYRO_TRAIL_LEN - n_trail + i)     % GYRO_TRAIL_LEN;
                let ib = (g.trail_head + GYRO_TRAIL_LEN - n_trail + i + 1) % GYRO_TRAIL_LEN;
                let raw_a = to_f32_3(g.trail[ia]);
                let raw_b = to_f32_3(g.trail[ib]);
                let off_a = [raw_a[0]-gpos_f32[0], raw_a[1]-gpos_f32[1], raw_a[2]-gpos_f32[2]];
                let off_b = [raw_b[0]-gpos_f32[0], raw_b[1]-gpos_f32[1], raw_b[2]-gpos_f32[2]];
                let tf  = i as f32 / n_trail as f32;
                let alp = tf * 0.85 + 0.05;
                let col = Color::new(g.color.0 * alp, g.color.1 * alp, g.color.2 * alp, alp);
                let (ax2, ay2) = proj(off_a);
                let (bx2, by2) = proj(off_b);
                draw_line(ax2, ay2, bx2, by2, 1.8, col);
            }
            if is_full {
                let i_last  = (g.trail_head + GYRO_TRAIL_LEN - 1) % GYRO_TRAIL_LEN;
                let i_first = g.trail_head % GYRO_TRAIL_LEN;
                let rl = to_f32_3(g.trail[i_last]);
                let rf = to_f32_3(g.trail[i_first]);
                let ol = [rl[0]-gpos_f32[0], rl[1]-gpos_f32[1], rl[2]-gpos_f32[2]];
                let of_= [rf[0]-gpos_f32[0], rf[1]-gpos_f32[1], rf[2]-gpos_f32[2]];
                let (lx, ly) = proj(ol);
                let (fx, fy) = proj(of_);
                draw_line(lx, ly, fx, fy, 1.8,
                          Color::new(g.color.0, g.color.1, g.color.2, 0.8));
            }
        }

        let axis_tip = proj(axis_f32);
        let circ_r = if is_sel { 8.0 } else { 5.0 };
        let line_w = if is_sel { 3.5 } else { 2.5 };
        draw_line(cx, cy, axis_tip.0, axis_tip.1, line_w, gcol);
        draw_circle(axis_tip.0, axis_tip.1, circ_r, gcol);
        draw_text(&format!("{}", gi + 1), axis_tip.0 + 7.0, axis_tip.1 - 4.0, 13.0, gcol);

        let up_tip = proj(up_f32);
        draw_line(cx, cy, up_tip.0, up_tip.1, 1.8, gcol_dim);
        draw_circle(up_tip.0, up_tip.1, 3.5, gcol_dim);
    }

    draw_circle(cx, cy, 5.0, Color::new(0.9, 0.75, 0.2, 0.95));

    draw_text("Gyroscope  Lense-Thirring Precession",
              px - 2.0, py + ph + 14.0, 13.5, Color::new(0.9, 0.7, 0.25, 1.0));
    let ag = &state.gyros[state.active_gyro];
    draw_text(&format!("Gyro[{}] cone={:.2} deg  Omega_LT={:.3e} rad/s  phi={:.2} deg",
                       state.active_gyro + 1,
                       ag.cone_angle.to_degrees(), ag.omega_mag, ag.angle_deg),
              px - 2.0, py + ph + 30.0, 12.0, gold);
}


#[macroquad::main("Kerr Black Hole Simulator")]
async fn main() {
    let material = load_material(
        ShaderSource::Glsl {
            vertex:   VERTEX_SHADER,
            fragment: FRAGMENT_SHADER,
        },
        MaterialParams {
            uniforms: vec![
                UniformDesc::new("iTime",        UniformType::Float1),
                UniformDesc::new("iResolution",  UniformType::Float2),
                UniformDesc::new("iCamPos",      UniformType::Float3),
                UniformDesc::new("iSpinParam",   UniformType::Float1),
                UniformDesc::new("iRisco",       UniformType::Float1),
                UniformDesc::new("iRphPro",      UniformType::Float1),
                UniformDesc::new("iRphRet",      UniformType::Float1),
                UniformDesc::new("iGyroPos0",    UniformType::Float3),
                UniformDesc::new("iGyroAxis0",   UniformType::Float3),
                UniformDesc::new("iGyroUp0",     UniformType::Float3),
                UniformDesc::new("iGyroColor0",  UniformType::Float3),
                UniformDesc::new("iGyroActive0", UniformType::Float1),
                UniformDesc::new("iGyroPos1",    UniformType::Float3),
                UniformDesc::new("iGyroAxis1",   UniformType::Float3),
                UniformDesc::new("iGyroUp1",     UniformType::Float3),
                UniformDesc::new("iGyroColor1",  UniformType::Float3),
                UniformDesc::new("iGyroActive1", UniformType::Float1),
                UniformDesc::new("iGyroPos2",    UniformType::Float3),
                UniformDesc::new("iGyroAxis2",   UniformType::Float3),
                UniformDesc::new("iGyroUp2",     UniformType::Float3),
                UniformDesc::new("iGyroColor2",  UniformType::Float3),
                UniformDesc::new("iGyroActive2", UniformType::Float1),
                UniformDesc::new("iGyroPos3",    UniformType::Float3),
                UniformDesc::new("iGyroAxis3",   UniformType::Float3),
                UniformDesc::new("iGyroUp3",     UniformType::Float3),
                UniformDesc::new("iGyroColor3",  UniformType::Float3),
                UniformDesc::new("iGyroActive3", UniformType::Float1),
            ],
            ..Default::default()
        },
    )
        .unwrap();

    let mut state       = SimState::new();
    let mut yaw:   f32  = 0.25;
    let mut pitch: f32  = 0.18;
    let mut radius: f32 = 18.0;
    let mut last_mouse  = mouse_position();
    let mut h2_init_set = false;
    let mut udp_sender  = UdpSender::new("127.0.0.1:5005", 30);

    loop {
        clear_background(BLACK);

        handle_input(&mut state, &mut yaw, &mut pitch, &mut radius, &mut last_mouse);

        let dt = get_frame_time().min(0.05) as f64;
        if !state.paused {
            let sdt = dt * state.time_scale;
            state.sim_time += sdt;
            lense_thirring_step(&mut state, sdt);
        }

        let cam_x = radius * pitch.cos() * yaw.sin();
        let cam_y = radius * pitch.sin();
        let cam_z = radius * pitch.cos() * yaw.cos();
        let _cam  = Vec3::new(cam_x, cam_y, cam_z);

        let cp  = [cam_x as f64, cam_y as f64, cam_z as f64];
        let fwd = normalize3([-cam_x as f64, -cam_y as f64, -cam_z as f64]);
        let h2n = h2_value(cp, fwd);
        if !h2_init_set && h2n > 1e-12 {
            state.h2_initial = h2n;
            h2_init_set = true;
        }
        if state.h2_initial > 1e-12 {
            state.h2_error = (h2n - state.h2_initial).abs() / state.h2_initial;
        }

        gl_use_material(&material);
        material.set_uniform("iTime",       state.sim_time as f32);
        material.set_uniform("iResolution", (screen_width(), screen_height()));
        material.set_uniform("iCamPos",     (cam_x, cam_y, cam_z));
        material.set_uniform("iSpinParam",  state.a_spin as f32);
        material.set_uniform("iRisco",      state.r_isco as f32);
        material.set_uniform("iRphPro",     state.r_ph_pro as f32);
        material.set_uniform("iRphRet",     state.r_ph_ret as f32);

        for gi in 0..MAX_GYROS {
            let g = &state.gyros[gi];
            let p = to_f32_3(g.pos);
            let a = to_f32_3(g.axis);
            let u = to_f32_3(g.up);
            let act = if g.active { 1.0f32 } else { 0.0f32 };
            match gi {
                0 => {
                    material.set_uniform("iGyroPos0",    (p[0], p[1], p[2]));
                    material.set_uniform("iGyroAxis0",   (a[0], a[1], a[2]));
                    material.set_uniform("iGyroUp0",     (u[0], u[1], u[2]));
                    material.set_uniform("iGyroColor0",  (g.color.0, g.color.1, g.color.2));
                    material.set_uniform("iGyroActive0", act);
                }
                1 => {
                    material.set_uniform("iGyroPos1",    (p[0], p[1], p[2]));
                    material.set_uniform("iGyroAxis1",   (a[0], a[1], a[2]));
                    material.set_uniform("iGyroUp1",     (u[0], u[1], u[2]));
                    material.set_uniform("iGyroColor1",  (g.color.0, g.color.1, g.color.2));
                    material.set_uniform("iGyroActive1", act);
                }
                2 => {
                    material.set_uniform("iGyroPos2",    (p[0], p[1], p[2]));
                    material.set_uniform("iGyroAxis2",   (a[0], a[1], a[2]));
                    material.set_uniform("iGyroUp2",     (u[0], u[1], u[2]));
                    material.set_uniform("iGyroColor2",  (g.color.0, g.color.1, g.color.2));
                    material.set_uniform("iGyroActive2", act);
                }
                3 => {
                    material.set_uniform("iGyroPos3",    (p[0], p[1], p[2]));
                    material.set_uniform("iGyroAxis3",   (a[0], a[1], a[2]));
                    material.set_uniform("iGyroUp3",     (u[0], u[1], u[2]));
                    material.set_uniform("iGyroColor3",  (g.color.0, g.color.1, g.color.2));
                    material.set_uniform("iGyroActive3", act);
                }
                _ => {}
            }
        }

        draw_rectangle(0.0, 0.0, screen_width(), screen_height(), WHITE);
        gl_use_default_material();

        draw_gyro_panel(&state);
        draw_hud(&state, radius);
        draw_legend();

        if let Some(ref mut sender) = udp_sender {
            sender.try_send(&state);
        }

        next_frame().await;
    }
}