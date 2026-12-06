---
type: Gripper
title: Servo gripper
material: /materials/petg.md
quantities:
  pinion_radius:
    value: 10.52
    unit: mm
    source: gripper-values-b2-pinion-radius
  servo_torque:
    value: 25.0
    unit: kg cm
    source: gripper-values-b3-servo-torque
  servo_closed_angle:
    value: 0.0
    unit: deg
    source: gripper-values-b4-servo-closed-angle
  servo_open_angle:
    value: 35.0
    unit: deg
    source: gripper-values-b5-servo-open-angle
  servo_refresh:
    value: 20000.0
    unit: us
    source: gripper-values-b6-servo-refresh
  jaw_stroke:
    value: 6.426302305843121
    unit: mm
    formula: /grippers/servo.md#pinion_radius * (/grippers/servo.md#servo_open_angle
      - /grippers/servo.md#servo_closed_angle) * 3.141592653589793 / 180
  jaw_force:
    value: 116.5238830798479
    unit: N
    formula: /grippers/servo.md#servo_torque * 9.80665 * 10 / (2 * /grippers/servo.md#pinion_radius)
  jaw_speed:
    value: 321.31511529215607
    unit: mm/s
    formula: /grippers/servo.md#jaw_stroke / (/grippers/servo.md#servo_refresh / 1000000)
sources:
- id: gripper-values-b2-pinion-radius
  resource: /documents/gripper-values.csv
  cell: B2
  value: '10.52'
- id: gripper-values-b3-servo-torque
  resource: /documents/gripper-values.csv
  cell: B3
  value: '25'
- id: gripper-values-b4-servo-closed-angle
  resource: /documents/gripper-values.csv
  cell: B4
  value: '0'
- id: gripper-values-b5-servo-open-angle
  resource: /documents/gripper-values.csv
  cell: B5
  value: '35'
- id: gripper-values-b6-servo-refresh
  resource: /documents/gripper-values.csv
  cell: B6
  value: '20000'
generated:
  by: twin gripper
  at: '2026-12-06T19:57:32+00:00'
---

# Servo gripper

- pinion_radius: 10.52 mm[^gripper-values-b2-pinion-radius]
- servo_torque: 25.0 kg cm[^gripper-values-b3-servo-torque]
- servo_closed_angle: 0.0 deg[^gripper-values-b4-servo-closed-angle]
- servo_open_angle: 35.0 deg[^gripper-values-b5-servo-open-angle]
- servo_refresh: 20000.0 us[^gripper-values-b6-servo-refresh]
- jaw_stroke: 6.426302305843121 mm = /grippers/servo.md#pinion_radius * (/grippers/servo.md#servo_open_angle - /grippers/servo.md#servo_closed_angle) * 3.141592653589793 / 180
- jaw_force: 116.5238830798479 N = /grippers/servo.md#servo_torque * 9.80665 * 10 / (2 * /grippers/servo.md#pinion_radius)
- jaw_speed: 321.31511529215607 mm/s = /grippers/servo.md#jaw_stroke / (/grippers/servo.md#servo_refresh / 1000000)

[^gripper-values-b2-pinion-radius]: /documents/gripper-values.csv, !B2
[^gripper-values-b3-servo-torque]: /documents/gripper-values.csv, !B3
[^gripper-values-b4-servo-closed-angle]: /documents/gripper-values.csv, !B4
[^gripper-values-b5-servo-open-angle]: /documents/gripper-values.csv, !B5
[^gripper-values-b6-servo-refresh]: /documents/gripper-values.csv, !B6
