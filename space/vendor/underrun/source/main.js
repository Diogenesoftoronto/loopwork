

var _underrun_started = false;
window.underrun_deploy_now = function() {
	if (_underrun_started) return;
	_underrun_started = true;
	_document.onclick = null;
	terminal_cancel();
	renderer_init();
	load_image('q2', function() {
		terminal_hide();
		renderer_bind_image(this);
		next_level(game_tick);
	});
};

terminal_write_line('INITIATING...');

audio_init(function(){
	if (_underrun_started) return;
	_document.onclick = window.underrun_deploy_now;
	terminal_run_intro();
});


