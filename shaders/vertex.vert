#version 450
layout(location = 0) in vec2 position;
layout(location = 1) in vec3 color;
layout(location = 2) in float desplazamiento;
layout(location = 3) in vec2 pos_instancia;
layout(location = 4) in int id;
layout(location = 5) in vec4 posicion_final;
layout(location = 6) in uint alternar_color;
layout(location = 7) in uint es_disparo;

layout(location = 0) out vec3 v_color;

// Recibe el ángulo desde Rust (egui)
layout(push_constant) uniform PushConstants {
	float angle;
}pc;

void main() {

	float s = sin(pc.angle);
	float c = cos(pc.angle);
	mat2 rot = mat2(c, -s, s, c);

	gl_Position = posicion_final;

	if (alternar_color == 1) {
		v_color = vec3(0.0);
	} else
		v_color = color;
}