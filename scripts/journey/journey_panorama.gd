extends Node
## M4d visual channel: 8-direction panorama capture + image-point raytrace.
## Registered as the `PanoramaCapture` autoload (project.godot).

const DIRECTIONS := 8
const VIEW_SIZE := 128
const EYE_HEIGHT := 1.6
const FOV_DEG := 60.0
var _vp: SubViewport
var _cam: Camera3D

func _ready():
    _vp = SubViewport.new()
    _vp.size = Vector2i(VIEW_SIZE, VIEW_SIZE)
    _vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
    add_child(_vp)
    _cam = Camera3D.new()
    _cam.fov = FOV_DEG
    _vp.add_child(_cam)
    var light := DirectionalLight3D.new()
    light.rotation_degrees = Vector3(-45, 30, 0)
    _vp.add_child(light)

# Single source of camera geometry for a given direction — capture and raytrace
# must agree exactly or a picked pixel won't map to the traced world point.
func _camera_transform(agent_pos: Vector3, direction: int) -> Transform3D:
    var angle := direction * TAU / DIRECTIONS
    var cam_pos := agent_pos + Vector3(0, EYE_HEIGHT, 0)
    # Look horizontally at eye level so the strip frames surroundings/occlusion,
    # not the floor.
    var look_target := cam_pos + Vector3(cos(angle), 0, sin(angle))
    return Transform3D(Basis(), cam_pos).looking_at(look_target, Vector3.UP)

func capture_panorama(agent_pos: Vector3) -> Array:
    var frames := []
    for i in range(DIRECTIONS):
        _cam.global_transform = _camera_transform(agent_pos, i)
        _vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
        await get_tree().process_frame
        await get_tree().process_frame
        var img = _vp.get_texture().get_image()
        if img:
            var buf = img.save_png_to_buffer()
            frames.append(Marshalls.raw_to_base64(buf))
    return frames

func raytrace_point(agent_pos: Vector3, image_x: int, image_y: int, direction: int) -> Dictionary:
    if direction < 0 or direction >= DIRECTIONS:
        return {"ok": false, "error": "invalid direction index"}
    var cam_transform := _camera_transform(agent_pos, direction)
    var fov_rad := deg_to_rad(FOV_DEG)
    var ndc_x := (float(image_x) / VIEW_SIZE - 0.5) * 2.0
    var ndc_y := -(float(image_y) / VIEW_SIZE - 0.5) * 2.0
    # Camera looks along its -Z; unproject the pixel through the same FOV.
    var ray_local := Vector3(ndc_x * tan(fov_rad / 2), ndc_y * tan(fov_rad / 2), -1).normalized()
    var ray_dir := (cam_transform.basis * ray_local).normalized()
    var cam_pos := cam_transform.origin
    var space: PhysicsDirectSpaceState3D = get_viewport().find_world_3d().direct_space_state
    var query := PhysicsRayQueryParameters3D.create(cam_pos, cam_pos + ray_dir * 50)
    var result: Dictionary = space.intersect_ray(query)
    if result:
        var pos: Vector3 = result["position"]
        return {"ok": true, "position": [pos.x, pos.y, pos.z]}
    return {"ok": false, "error": "miss"}
