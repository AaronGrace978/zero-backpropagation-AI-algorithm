#![cfg_attr(target_arch = "wasm32", no_std)]
#![cfg(any(target_arch = "wasm32", test))]

const TICK_MS: f64 = 1000.0 / 60.0;
const MAX_TICKS: u32 = 8;

#[derive(Clone, Copy)]
struct Stroke {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    down: bool,
    dirty: bool,
}

enum Pass {
    Seed { scene: u32 },
    Paint { stroke: Stroke, material: u32, radius: u32, tick: u32 },
    Simulate { tick: u32, scene: u32, emit: bool },
}

struct Sandbox {
    stroke: Stroke,
    tick: u32,
    scene: u32,
    material: u32,
    radius: u32,
    emit: bool,
    reset: bool,
    paused: bool,
    single: bool,
    rate: f64,
    previous: f64,
    elapsed: f64,
}

impl Sandbox {
    const fn new() -> Self {
        Self {
            stroke: Stroke { x0: 0, y0: 0, x1: 0, y1: 0, down: false, dirty: false },
            tick: 0,
            scene: 0,
            material: 1,
            radius: 16,
            emit: true,
            reset: true,
            paused: false,
            single: false,
            rate: 1.0,
            previous: -1.0,
            elapsed: 0.0,
        }
    }

    fn pointer(&mut self, x: i32, y: i32, down: bool) {
        if down && !self.stroke.down && !self.stroke.dirty {
            self.stroke.x0 = x;
            self.stroke.y0 = y;
        }
        if down || self.stroke.down {
            self.stroke.x1 = x;
            self.stroke.y1 = y;
            self.stroke.dirty = true;
        }
        self.stroke.down = down;
    }

    fn scene(&mut self, id: u32) {
        self.scene = id.min(2);
        self.tick = 0;
        self.elapsed = 0.0;
        self.single = false;
        self.reset = true;
        self.stroke.down = false;
        self.stroke.dirty = false;
    }

    fn frame(&mut self, now: f64, mut pass: impl FnMut(Pass)) {
        let dt = if self.previous < 0.0 { 0.0 } else { (now - self.previous).clamp(0.0, 100.0) };
        self.previous = now;
        if self.reset {
            self.reset = false;
            pass(Pass::Seed { scene: self.scene });
        }
        if self.stroke.down || self.stroke.dirty {
            pass(Pass::Paint { stroke: self.stroke, material: self.material, radius: self.radius, tick: self.tick });
            self.stroke.x0 = self.stroke.x1;
            self.stroke.y0 = self.stroke.y1;
            self.stroke.dirty = false;
        }
        if !self.paused {
            self.elapsed += dt * self.rate;
        }

        // Drop missed ticks on slow frames instead of piling more GPU work
        // onto a frame that is already behind schedule.
        let budget = if dt > 1.8 * TICK_MS {
            if self.rate > 1.0 { 2 } else { 1 }
        } else {
            MAX_TICKS
        };
        let mut count = 0;
        while count < budget && (self.single || (!self.paused && self.elapsed >= TICK_MS)) {
            if self.single {
                self.single = false;
            } else {
                self.elapsed -= TICK_MS;
            }
            pass(Pass::Simulate { tick: self.tick, scene: self.scene, emit: self.emit });
            self.tick = self.tick.wrapping_add(1);
            count += 1;
        }
        if count == budget {
            self.elapsed = self.elapsed.min(TICK_MS);
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::{Pass, Sandbox};
    use core::cell::UnsafeCell;

    // Browser callbacks call this module sequentially on one thread. Imported
    // GPU functions issue GL commands and never re-enter the Wasm exports.
    struct MainThread(UnsafeCell<Sandbox>);
    unsafe impl Sync for MainThread {}
    static ENGINE: MainThread = MainThread(UnsafeCell::new(Sandbox::new()));

    #[link(wasm_import_module = "gpu")]
    extern "C" {
        fn seed(scene: u32);
        fn paint(x0: i32, y0: i32, x1: i32, y1: i32, material: u32, radius: u32, tick: u32);
        fn simulate(tick: u32, scene: u32, emit: u32);
    }

    fn with_engine<T>(f: impl FnOnce(&mut Sandbox) -> T) -> T {
        unsafe { f(&mut *ENGINE.0.get()) }
    }

    #[no_mangle]
    pub extern "C" fn frame(now: f64) {
        with_engine(|engine| engine.frame(now, |pass| unsafe {
            match pass {
                Pass::Seed { scene } => seed(scene),
                Pass::Paint { stroke, material, radius, tick } => {
                    paint(stroke.x0, stroke.y0, stroke.x1, stroke.y1, material, radius, tick)
                }
                Pass::Simulate { tick, scene, emit } => simulate(tick, scene, emit as u32),
            }
        }));
    }

    #[no_mangle]
    pub extern "C" fn set_scene(id: u32) { with_engine(|e| e.scene(id)); }

    #[no_mangle]
    pub extern "C" fn set_paused(paused: u32) {
        with_engine(|e| { e.paused = paused != 0; e.elapsed = 0.0; });
    }

    #[no_mangle]
    pub extern "C" fn step_once() { with_engine(|e| e.single = true); }

    #[no_mangle]
    pub extern "C" fn set_rate(milli: u32) {
        with_engine(|e| e.rate = milli.clamp(250, 4000) as f64 / 1000.0);
    }

    #[no_mangle]
    pub extern "C" fn set_material(id: u32) { with_engine(|e| e.material = id.min(6)); }

    #[no_mangle]
    pub extern "C" fn set_radius(radius: u32) { with_engine(|e| e.radius = radius.clamp(2, 64)); }

    #[no_mangle]
    pub extern "C" fn set_emitters(enabled: u32) { with_engine(|e| e.emit = enabled != 0); }

    #[no_mangle]
    pub extern "C" fn pointer(x: i32, y: i32, down: u32) {
        with_engine(|e| e.pointer(x, y, down != 0));
    }

    #[no_mangle]
    pub extern "C" fn ticks() -> u32 { with_engine(|e| e.tick) }

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        core::arch::wasm32::unreachable()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_paused_world_still_paints_and_single_steps() {
        let mut world = Sandbox::new();
        world.paused = true;
        world.scene(1);
        world.pointer(4, 5, true);
        world.pointer(7, 9, false);
        let mut passes = vec![];
        world.frame(0.0, |pass| passes.push(pass));
        assert!(matches!(passes[0], Pass::Seed { scene: 1 }));
        assert!(matches!(passes[1], Pass::Paint {
            stroke: Stroke { x0: 4, y0: 5, x1: 7, y1: 9, .. },
            material: 1, radius: 16, tick: 0,
        }));
        world.single = true;
        passes.clear();
        world.frame(100.0, |pass| passes.push(pass));
        assert!(matches!(passes.as_slice(), [Pass::Simulate { tick: 0, scene: 1, emit: true }]));
        world.frame(200.0, |_| panic!("paused world advanced"));
    }

    #[test]
    fn fixed_rate_and_bounded_catchup() {
        let mut world = Sandbox::new();
        world.frame(0.0, |_| ());
        for time in [17.0, 34.0, 51.0] {
            world.frame(time, |_| ());
        }
        assert_eq!(world.tick, 3);
        world.rate = 2.0;
        world.frame(10_000.0, |_| ());
        assert_eq!(world.tick, 5);
        world.scene(2);
        assert_eq!(world.tick, 0);
    }
}
