// Lever-arm thrust stand for tinywhoop / toothpick motors.
//
// An L-shaped arm pivots on a press-fit pin held by two cheeks on the base.
// The motor sits at the top of the vertical leg with its thrust horizontal;
// the end of the horizontal leg presses a contact nub onto a kitchen scale.
// With lever_h == lever_l the scale reads thrust 1:1 (after taring the arm's
// resting weight).
//
// The arm prints lying on its side; the post tapers up to a thin solid
// mounting tab that widens to one side only, so it still sits flat on the bed.
// Mount the motor on the scale-facing (-X) side of the tab, prop facing the
// scale, spinning so it pulls toward the scale (normal tractor direction).
// That pushes the arm down onto the scale and blows the wash away from it.
//
// Render a part with:  openscad -D 'part="arm"' -o arm.stl thrust_stand.scad
// part = "base" | "arm" | "pin" | "plate" (all three laid out for one print)
//        | "assembly" (assembled, for viewing)

part = "assembly";

$fn = 64;

// ---- Geometry (assembled frame: Z up, pivot axis along Y, scale toward -X)
contact_z  = 28;     // base bottom -> bottom of the scale contact nub
lever_l    = 120;    // pivot -> scale contact, horizontal
lever_h    = 120;    // pivot -> motor axis, vertical
arm_t      = 6;      // arm thickness along the pivot axis
beam_h     = 10;     // horizontal leg height
nub_r      = 3;      // contact nub radius (rounded, so the contact point is defined)
nub_drop   = 2;      // nub protrudes this far below the beam
beam_z0    = contact_z + nub_drop;     // beam bottom
pivot_z    = beam_z0 + beam_h / 2;     // pivot on the beam centreline
hub_r      = 9;      // cheek top radius on the base
post_w     = 10;     // vertical leg width (X)

// ---- Pin and fits
pin_d       = 4.0;
pin_free_d  = 4.5;   // hole in the arm (arm spins freely on the pin)
pin_press_d = 3.85;  // hole in the cheeks (press fit; tune for your printer)
side_gap    = 0.4;   // clearance between arm and each cheek
cheek_t     = 5;
pin_head_d  = 8;
pin_head_t  = 2;
pin_len     = 2 * cheek_t + 2 * side_gap + arm_t;

// ---- Base
base_t     = 5;
base_x0    = -25;    // scale side edge
base_x1    = 95;
base_w     = 76;
cheek_w    = 2 * hub_r;
screw_d    = 4.5;    // holes for screwing / clamping the base down
gusset_out = 12;
gusset_h   = 25;
gusset_t   = 4;

// ---- Motor mounting tab: solid, at the tapered top of the post, flush with
// the post's outer (+X) face.  It spans y = 0..mount_w so it lies flat on the
// bed; both hole patterns share one centre in the middle of the tab.  The
// sideways offset from the arm is along the pivot axis, so it doesn't change
// the lever ratio.  Holes run along X.
mount_t    = 3;      // thin so the short stock motor screws still reach
mount_hh   = 9;      // half height (Z)
mount_w    = 16;     // along Y
mount_fade = 20;     // length of the ramp from the post out to the full tab width
mount_taper = 30;    // length over which the post narrows to the tab thickness
motor_z    = pivot_z + lever_h;
mount_x0   = post_w / 2 - mount_t;      // motor seats here

// pattern: [hole count, bolt circle dia, hole dia, first hole angle,
//           counterbore dia (0 = none)]
patterns = [
    [3, 6.6, 1.6, 90, 3.0],  // 0802/1002 whoop: 3x M1.4 on 6.6 mm, button heads sunk
    [4, 9, 2.2, 45, 0],      // toothpick (15.8 mm bell): 4x M2 on 9 mm circle (square diagonal)
];
cb_web = 1.0;                // material left under a counterbored screw head
bore_d = 4.0;                // shaft / circlip clearance (keeps 0.5 mm web to the screw holes)

// ======================================================================

module teardrop_y(d, len) {
    // Hole along Y that prints without support when the part stands in Z.
    rotate([90, 0, 0]) linear_extrude(len, center = true) {
        circle(d = d);
        rotate(45) square(d / 2);
    }
}

module base() {
    yc = arm_t / 2;
    difference() {
        union() {
            // plate
            translate([0, yc, 0]) linear_extrude(base_t)
                offset(r = 5) offset(delta = -5)
                    translate([base_x0, -base_w / 2]) square([base_x1 - base_x0, base_w]);
            for (s = [-1, 1]) {
                y_in  = s < 0 ? -side_gap - cheek_t : arm_t + side_gap;
                // cheek
                translate([0, y_in, 0]) hull() {
                    translate([-cheek_w / 2, 0, 0]) cube([cheek_w, cheek_t, 1]);
                    translate([0, 0, pivot_z]) rotate([-90, 0, 0]) cylinder(r = hub_r, h = cheek_t);
                }
                // gussets against side loads
                y_face = s < 0 ? y_in : y_in + cheek_t;
                for (gx = [-cheek_w / 2, cheek_w / 2 - gusset_t])
                    translate([gx + gusset_t, y_face, 0]) rotate([0, -90, 0])
                        linear_extrude(gusset_t)
                            polygon([[0, 0], [gusset_h, 0], [0, s * gusset_out]]);
            }
        }
        translate([0, yc, pivot_z]) teardrop_y(pin_press_d, pin_len + 2);
        // lead-in chamfers on the outer faces
        for (s = [-1, 1])
            translate([0, yc + s * pin_len / 2, pivot_z]) rotate([s * 90, 0, 0])
                cylinder(d1 = pin_press_d + 2, d2 = pin_press_d - 0.1, h = 1.4, center = true);
        // corner holes
        for (x = [base_x0 + 8, base_x1 - 8], y = [-base_w / 2 + 8, base_w / 2 - 8])
            translate([x, yc + y, -1]) cylinder(d = screw_d, h = base_t + 2);
    }
}

module arm_profile() {
    // XZ outline of the L, extruded through the arm thickness.
    // horizontal leg, running through the pivot corner
    translate([-lever_l - 4, beam_z0]) square([lever_l + 4 + post_w / 2, beam_h]);
    // contact nub
    translate([-lever_l, beam_z0 + nub_r - nub_drop]) circle(r = nub_r);
    // vertical leg, full width, tapering into the tab at the top
    polygon([[-post_w / 2, beam_z0], [post_w / 2, beam_z0],
             [post_w / 2, motor_z + mount_hh], [mount_x0, motor_z + mount_hh],
             [mount_x0, motor_z - mount_hh],
             [-post_w / 2, motor_z - mount_hh - mount_taper]]);
    // corner gusset
    polygon([[-post_w / 2, beam_z0 + beam_h], [-post_w / 2 - 22, beam_z0 + beam_h],
             [-post_w / 2, beam_z0 + beam_h + 22]]);
}

module arm() {
    difference() {
        union() {
            rotate([90, 0, 0]) mirror([0, 0, 1]) linear_extrude(arm_t) arm_profile();
            // tab widened to mount_w, ramping out of the post below it
            hull() {
                translate([mount_x0, 0, motor_z - mount_hh]) cube([mount_t, mount_w, 2 * mount_hh]);
                translate([mount_x0, 0, motor_z - mount_hh - mount_fade]) cube([mount_t, arm_t, 0.01]);
            }
        }
        translate([0, arm_t / 2, pivot_z]) rotate([90, 0, 0])
            cylinder(d = pin_free_d, h = arm_t + 2, center = true);
        translate([0, mount_w / 2, motor_z]) rotate([0, 90, 0]) {
            cylinder(d = bore_d, h = 40, center = true);
            for (p = patterns, i = [0 : p[0] - 1])
                rotate(p[3] + i * 360 / p[0]) translate([p[1] / 2, 0, 0]) {
                    cylinder(d = p[2], h = 40, center = true);
                    // flat counterbore from the screw-head (+X) side
                    if (p[4] > 0) translate([0, 0, mount_x0 + cb_web]) cylinder(d = p[4], h = 40);
                }
        }
    }
}

module pin() {
    cylinder(d = pin_head_d, h = pin_head_t);
    translate([0, 0, pin_head_t]) {
        cylinder(d = pin_d, h = pin_len - 0.6);
        translate([0, 0, pin_len - 0.6]) cylinder(d1 = pin_d, d2 = pin_d - 1, h = 0.6);
    }
}

// ---- Print orientations
module arm_print() {
    // lie flat on the y = 0 face
    translate([lever_l + 4, motor_z + mount_hh, 0]) rotate([90, 0, 0]) arm();
}
module base_print() { translate([-base_x0, base_w / 2 - arm_t / 2, 0]) base(); }

if (part == "base") base();
else if (part == "arm") arm_print();
else if (part == "pin") pin();
else if (part == "plate") {
    // 256 x 256 bed
    translate([5, 5, 0]) base_print();
    translate([5, 95, 0]) arm_print();
    translate([190, 30, 0]) pin();
}
else {
    color("tan") base();
    color("steelblue") arm();
    color("orange") translate([0, -side_gap - cheek_t - pin_head_t, pivot_z])
        rotate([-90, 0, 0]) pin();
}
