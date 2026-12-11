extends SceneTree
## 裸引擎算力微基准:1e7 次 GDScript sin 循环。跨机对比用,
## 与仿真负载无关(诊断 2026-10-22 Windows/Mac 步进 8 倍差)。
func _init() -> void:
	var t0 := Time.get_ticks_usec()
	var acc := 0.0
	for i in range(10000000):
		acc += sin(float(i) * 0.001)
	var dt := (Time.get_ticks_usec() - t0) / 1e6
	print("ubench 1e7 sin-loop: %.2fs (acc=%.2f)" % [dt, acc])
	quit()
