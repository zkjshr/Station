extends SceneTree
## Usage: godot --headless --path . --script tests/test_central_dispatch.gd
## CentralDispatcher.choose 纯函数单测:makespan 列表调度的出口选择
## (服务开始 = max(avail, arrival),完成 = start + 1/rate,选完成最早)。

var _failed: bool = false

func _check(cond: bool, msg: String) -> void:
	if not cond:
		_failed = true
		push_error("CHECK FAILED: " + msg)

func _initialize() -> void:
	# 两出口都空(avail=0):选到达最早的(近的那个)
	_check(CentralDispatcher.choose([2.0, 5.0], [0.0, 0.0], [1.0, 1.0]) == 0,
		"both idle -> nearest arrival")
	# exit0 已积压 10s,exit1 空:即使 exit0 更近也应去 exit1(避免排队)
	# fin0 = max(10,2)+1 = 11;fin1 = max(0,5)+1 = 6 → 选 1
	_check(CentralDispatcher.choose([2.0, 5.0], [10.0, 0.0], [1.0, 1.0]) == 1,
		"backlogged exit avoided even if nearer")
	# 到达晚于出口排空(max 取 arrival,不double-count):exit0 5s后排空,
	# 行人 8s 才到 → fin0 = max(5,8)+1 = 9;exit1 空但更远 → fin1 = max(0,10)+1=11
	# 选 0(到了刚好排空,不白等)
	_check(CentralDispatcher.choose([8.0, 10.0], [5.0, 0.0], [1.0, 1.0]) == 0,
		"max(avail,arrival): arrive after drain -> no double-count")
	# 服务率差异:窄出口(rate 0.5)服务慢,宽出口(rate 2.0)快
	# fin0 = max(0,3)+1/0.5 = 5;fin1 = max(0,4)+1/2 = 4.5 → 选 1(宽出口)
	_check(CentralDispatcher.choose([3.0, 4.0], [0.0, 0.0], [0.5, 2.0]) == 1,
		"wider exit wins on service rate")
	if _failed:
		quit(1)
	else:
		print("PASS test_central_dispatch")
		quit(0)
