extends SceneTree
func _initialize():
	var cd = CentralDispatcher.new()
	print("compile OK choose=", CentralDispatcher.choose([8.0,10.0],[5.0,0.0],[1.0,1.0]))
	quit(0)
