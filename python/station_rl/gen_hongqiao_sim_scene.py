"""生成 station_hongqiao_sim.tscn:虹桥精细 GLB 视觉 + station_train 仿真栈。

几何对齐:GLB 世界坐标 (x_rh, z_rh高, -y_rh)(虹桥原点、楼面 y=12);
仿真布局坐标 (x_rh-cx, y, y_rh-cy)(布局原点、地面 y=0)。
DetailRoot 整体变换 diag(1,1,-1) + origin(-cx, -12, -cy) 完成对齐
(z 镜像由 doubleSided 封闭实体吸收)。
"""
import json

SRC = 'stages/rhino/hongqiao_glb'
OUT = 'stages/station/station_hongqiao_sim.tscn'

man = json.load(open(SRC + '/obj_manifest.json', encoding='utf-8'))['objects']
dump = json.load(open('stages/rhino/hongqiao_dump.json', encoding='utf-8'))['objects']
F1 = next(o for o, m in zip(dump, man) if m['layer'] == 'F1')
b = F1['bbox']
cx = (b[0] + b[3]) / 2 / 1000.0      # Rhino 米
cy = (b[1] + b[4]) / 2 / 1000.0
floor_top = b[5] / 1000.0            # 12.0
print('align: cx=%.3f cy=%.3f floor_top=%.2f' % (cx, cy, floor_top))

lines = ['[gd_scene format=3]', '',
         '[ext_resource type="Script" path="res://scripts/station/station_builder.gd" id="1_builder"]',
         '[ext_resource type="Script" path="res://scripts/crowd/crowd_manager.gd" id="2_crowd"]',
         '[ext_resource type="PackedScene" path="res://scenes/pedestrian.tscn" id="3_ped"]',
         '[ext_resource type="PackedScene" path="res://scenes/player.tscn" id="4_player"]',
         '[ext_resource type="PackedScene" path="res://scenes/camera_controller.tscn" id="5_cam"]',
         '[ext_resource type="Script" path="res://scripts/input_controller.gd" id="6_input"]',
         '[ext_resource type="Script" path="res://scripts/semantic/station_semantics.gd" id="7_sem"]',
         '[ext_resource type="Script" path="res://scripts/rl/episode_controller.gd" id="8_epc"]',
         '[ext_resource type="PackedScene" path="res://scenes/pedestrian_m.tscn" id="9_ped_m"]',
         '[ext_resource type="Script" path="res://scripts/station/demo_hud.gd" id="10_hud"]',
         '[ext_resource type="Script" path="res://scripts/debug/ped_debug_panel.gd" id="11_dbgpanel"]']
for i, m in enumerate(man):
    lines.append('[ext_resource type="PackedScene" path="res://stages/rhino/hongqiao_glb/%s" id="d%03d"]' % (m['file'], i))
lines += ['',
          '[sub_resource type="NavigationMesh" id="NavigationMesh_hq"]',
          'geometry_parsed_geometry_type = 0',
          'cell_height = 0.1',
          'agent_height = 1.8',
          'agent_radius = 0.4', '',
          '[sub_resource type="ProceduralSkyMaterial" id="sky_mat"]',
          'sky_horizon_color = Color(0.66224277, 0.6717428, 0.6867428, 1)',
          'ground_horizon_color = Color(0.66224277, 0.6717428, 0.6867428, 1)', '',
          '[sub_resource type="Sky" id="sky"]',
          'sky_material = SubResource("sky_mat")', '',
          '[sub_resource type="Environment" id="env"]',
          'background_mode = 2',
          'sky = SubResource("sky")',
          'tonemap_mode = 2',
          'glow_enabled = true', '',
          '[node name="Station" type="Node3D"]', '',
          # 仿真几何(builder):navmesh/碰撞/出口/出生;visible=false 隐藏盒子,
          # 烘焙源为节点树收集不查可见性
          '[node name="StationBuilder" type="NavigationRegion3D" parent="."]',
          'visible = false',
          'navigation_mesh = SubResource("NavigationMesh_hq")',
          'script = ExtResource("1_builder")',
          'layout_path = "res://stages/rhino/hongqiao_layout.json"', '',
          # 精细视觉(GLB):整树对齐变换(z 镜像 + 下移楼面)
          '[node name="DetailRoot" type="Node3D" parent="."]',
          'transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, -1, %.4f, %.4f, %.4f)' % (-cx, -floor_top, -cy), '']
for i, m in enumerate(man):
    lines.append('[node name="%s_%s" parent="DetailRoot" instance=ExtResource("d%03d")]' % (m['obj'], m['layer'], i))
    lines.append('')
lines += [
    '[node name="StationSemantics" type="Node" parent="." node_paths=PackedStringArray("station_builder")]',
    'script = ExtResource("7_sem")',
    'station_builder = NodePath("../StationBuilder")', '',
    '[node name="CrowdManager" type="Node3D" parent="." node_paths=PackedStringArray("station_builder")]',
    'script = ExtResource("2_crowd")',
    'pedestrian_scene = ExtResource("3_ped")',
    'pedestrian_scene_m = ExtResource("9_ped_m")',
    'tier = "m"',
    'station_builder = NodePath("../StationBuilder")', '',
    '[node name="EpisodeController" type="Node" parent="." node_paths=PackedStringArray("crowd_manager", "station_builder")]',
    'script = ExtResource("8_epc")',
    'crowd_manager = NodePath("../CrowdManager")',
    'station_builder = NodePath("../StationBuilder")', '',
    '[node name="WorldEnvironment" type="WorldEnvironment" parent="."]',
    'environment = SubResource("env")', '',
    '[node name="DirectionalLight3D" type="DirectionalLight3D" parent="."]',
    'transform = Transform3D(0.5000001, -0.75, 0.4330126, 2.7805946e-08, 0.49999994, 0.8660255, -0.8660254, -0.4330128, 0.25000006, 0, 10, 0)',
    'shadow_enabled = true', '',
    '[node name="InputController" type="Node" parent="." node_paths=PackedStringArray("camera")]',
    'script = ExtResource("6_input")',
    'camera = NodePath("../OrbitalCamera/SpringArm/Camera")', '',
    '[node name="Player" parent="." node_paths=PackedStringArray("input_controller") instance=ExtResource("4_player")]',
    'transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 20)',
    'input_controller = NodePath("../InputController")', '',
    '[node name="OrbitalCamera" parent="." node_paths=PackedStringArray("target_to_follow") instance=ExtResource("5_cam")]',
    'target_to_follow = NodePath("../Player")', '',
    '[node name="DemoHUD" type="CanvasLayer" parent="." node_paths=PackedStringArray("crowd_manager", "episode_controller")]',
    'script = ExtResource("10_hud")',
    'crowd_manager = NodePath("../CrowdManager")',
    'episode_controller = NodePath("../EpisodeController")',
    'autostart_cohort = true', '',
    '[node name="PedDebugPanel" type="CanvasLayer" parent="."]',
    'script = ExtResource("11_dbgpanel")', '',
]
open(OUT, 'w', encoding='utf-8', newline='\n').write('\n'.join(lines))
print('written:', OUT, '|', len(man), 'GLB instances')
