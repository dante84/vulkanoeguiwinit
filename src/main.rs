use egui_winit_vulkano::egui::RichText;
use egui_winit_vulkano::{Gui, GuiConfig, egui};
use std::sync::Arc;
use std::time::{Duration, Instant};
use std::vec;
use vulkano::buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage, Subbuffer};
use vulkano::command_buffer::allocator::StandardCommandBufferAllocator;
use vulkano::command_buffer::{
    AutoCommandBufferBuilder, CommandBufferUsage, RenderPassBeginInfo, SubpassBeginInfo,
    SubpassContents,
};
use vulkano::device::{Device, Queue};
use vulkano::format::Format;
use vulkano::image::view::ImageView;
use vulkano::memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator};
use vulkano::pipeline::graphics::GraphicsPipelineCreateInfo;
use vulkano::pipeline::graphics::color_blend::{ColorBlendAttachmentState, ColorBlendState};
use vulkano::pipeline::graphics::input_assembly::InputAssemblyState;
use vulkano::pipeline::graphics::multisample::MultisampleState;
use vulkano::pipeline::graphics::rasterization::RasterizationState;
use vulkano::pipeline::graphics::vertex_input::{Vertex, VertexDefinition};
use vulkano::pipeline::graphics::viewport::{Viewport, ViewportState};
use vulkano::pipeline::layout::PipelineDescriptorSetLayoutCreateInfo;
use vulkano::pipeline::{
    GraphicsPipeline, Pipeline, PipelineLayout, PipelineShaderStageCreateInfo,
};
use vulkano::render_pass::{Framebuffer, FramebufferCreateInfo, RenderPass, Subpass};
use vulkano::sync::GpuFuture;
use vulkano_util::context::{VulkanoConfig, VulkanoContext};
use vulkano_util::window::{VulkanoWindows, WindowDescriptor};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::WindowId;

use glam::camera::rh::{proj, view};
use glam::{Mat4, Vec3, Vec4};

pub const INSTANCIAS_MAXIMAS: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq)]
enum TipoInstancia {
    Jugador,
    Enemigo,
    Disparo,
}

// 1. Estructura de los vértices del triángulo
#[derive(BufferContents, Vertex, Clone, Copy)]
#[repr(C)]
struct MyVertex {
    #[format(R32G32_SFLOAT)]
    position: [f32; 2],
    #[format(R32G32B32_SFLOAT)]
    color: [f32; 3],
    #[format(R32G32B32A32_SFLOAT)]
    pub posicion_final: [f32; 4],
}

#[derive(BufferContents, Vertex, Clone, Copy)]
#[repr(C)]
pub struct InstanceData {
    #[format(R32_UINT)]
    alternar_color: u32,
    #[format(R32_UINT)]
    es_disparo: u32,
}

pub struct InstanciaLogica {
    tipo_instancia: TipoInstancia,
    matriz_escala: Mat4,
    matriz_rotacion: Mat4,
    velocidad: f32,
    pos_instancia: [f32; 2],
    tiempo: f32,
    id: i8,
    posicion_final: [f32; 12],
}

// 2. Shaders GLSL compilados automáticamente a SPIR-V
mod vs {
    vulkano_shaders::shader! {
     ty: "vertex",
     path: "shaders/vertex.vert",

    }
}

mod fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        path: "shaders/fragment.frag",

    }
}

// 3. Renderizador dedicado para nuestra escena
struct TriangleRenderer {
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>, // <-- Guardamos el allocator
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    vertex_buffer: Subbuffer<[MyVertex]>,
    render_pass: Arc<RenderPass>,

    pipeline: Arc<GraphicsPipeline>,
    pub mover_izquierda: bool,
    pub mvp_: Mat4,
    pub vertices_cpu: [MyVertex; 6],
    pub vertices_activos: u32,
}

impl TriangleRenderer {
    fn new(context: &VulkanoContext, format: Format) -> Self {
        let device = context.device().clone();
        let queue = context.graphics_queue().clone();
        let memory_allocator = Arc::new(StandardMemoryAllocator::new_default(device.clone()));
        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            Default::default(),
        ));

        // Vértices de un triángulo RGB
        let vertices = [
            MyVertex {
                position: [-0.5, -0.5],
                color: [0.0, 1.0, 0.0],
                posicion_final: [0.0, 0.0, 0.0, 0.0],
            },
            MyVertex {
                position: [-0.5, 0.5],
                color: [1.0, 0.0, 0.0],
                posicion_final: [0.0, 0.0, 0.0, 0.0],
            },
            MyVertex {
                position: [0.5, 0.5],
                color: [0.0, 0.0, 1.0],
                posicion_final: [0.0, 0.0, 0.0, 0.0],
            },
            MyVertex {
                position: [-0.5, -0.5],
                color: [0.0, 0.0, 1.0],
                posicion_final: [0.0, 0.0, 0.0, 0.0],
            },
            MyVertex {
                position: [0.5, 0.5],
                color: [0.0, 0.0, 1.0],
                posicion_final: [0.0, 0.0, 0.0, 0.0],
            },
            MyVertex {
                position: [0.5, -0.5],
                color: [0.0, 0.0, 1.0],
                posicion_final: [0.0, 0.0, 0.0, 0.0],
            },
        ];

        let vertices_cpu = vertices.clone();

        let vertex_buffer = Buffer::from_iter(
            memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::VERTEX_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            vertices.repeat(INSTANCIAS_MAXIMAS),
        )
        .unwrap();

        // RenderPass con LoadOp::Clear para limpiar el fondo antes de dibujar
        let render_pass = vulkano::single_pass_renderpass!(
                    device.clone(),
                    attachments: {
                        color: {
                            format: format,
                            samples: 1,
                            load_op: Clear,
                            store_op: Store,
        initial_layout: vulkano::image::ImageLayout::Undefined,
                            final_layout: vulkano::image::ImageLayout::ColorAttachmentOptimal,
                        },
                    },
                    pass: {
                        color: [color],
                        depth_stencil: {},
                    },
                )
        .unwrap();

        let vs = vs::load(device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();
        let fs = fs::load(device.clone())
            .unwrap()
            .entry_point("main")
            .unwrap();

        let vertex_input_state = [MyVertex::per_vertex(), InstanceData::per_instance()]
            .definition(&vs)
            .unwrap();
        let stages = [
            PipelineShaderStageCreateInfo::new(vs),
            PipelineShaderStageCreateInfo::new(fs),
        ];

        let layout = PipelineLayout::new(
            device.clone(),
            PipelineDescriptorSetLayoutCreateInfo::from_stages(&stages)
                .into_pipeline_layout_create_info(device.clone())
                .unwrap(),
        )
        .unwrap();

        let subpass = Subpass::from(render_pass.clone(), 0).unwrap();

        let pipeline = GraphicsPipeline::new(
            device.clone(),
            None,
            GraphicsPipelineCreateInfo {
                stages: stages.into_iter().collect(),
                vertex_input_state: Some(vertex_input_state),
                input_assembly_state: Some(InputAssemblyState::default()),

                viewport_state: Some(ViewportState {
                    viewports: [Viewport::default()].into_iter().collect(),
                    scissors: [vulkano::pipeline::graphics::viewport::Scissor::default()]
                        .into_iter()
                        .collect(),
                    ..Default::default()
                }),
                rasterization_state: Some(RasterizationState::default()),
                multisample_state: Some(MultisampleState::default()),
                color_blend_state: Some(ColorBlendState::with_attachment_states(
                    subpass.num_color_attachments(),
                    ColorBlendAttachmentState::default(),
                )),
                dynamic_state: [
                    vulkano::pipeline::DynamicState::Viewport,
                    vulkano::pipeline::DynamicState::Scissor,
                ]
                .into_iter()
                .collect(),
                subpass: Some(subpass.into()),
                ..GraphicsPipelineCreateInfo::layout(layout)
            },
        )
        .unwrap();

        Self {
            device,
            queue,
            command_buffer_allocator,
            memory_allocator,
            vertex_buffer,
            render_pass,
            pipeline,
            mover_izquierda: false,
            mvp_: Mat4::IDENTITY,
            vertices_cpu: vertices_cpu,
            vertices_activos: 0,
        }
    }

    fn draw(
        &mut self,
        before_future: Box<dyn GpuFuture>,
        image_view: Arc<ImageView>,
        clear_color: [f32; 4],
        angle: f32,
        instancias: &[InstanceData], // <-- Tu vector de instancias desde App
    ) -> Box<dyn GpuFuture> {
        if instancias.is_empty() {
            return before_future;
        }
        // Creamos el instance_buffer dinámicamente desde tu vector de Rust
        let instance_buffer = Buffer::from_iter(
            self.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::VERTEX_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            instancias.iter().copied(),
        )
        .unwrap();
        let extent = image_view.image().extent();

        let framebuffer = Framebuffer::new(
            self.render_pass.clone(),
            FramebufferCreateInfo {
                attachments: vec![image_view],
                ..Default::default()
            },
        )
        .unwrap();

        let mut builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();

        let viewport = Viewport {
            offset: [0.0, 0.0],
            extent: [extent[0] as f32, extent[1] as f32],
            depth_range: 0.0..=1.0,
        };

        let mut modelo =
            Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5))
        //* Mat4::from_rotation_y(angle)
        ;

        if self.mover_izquierda {
            modelo.x_axis += 0.25;
        }

        let vista = view::look_at_mat4(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);

        let proyeccion = proj::vulkan::perspective(45.0_f32.to_radians(), 1.25, 0.1, 100.0);

        let mvp = proyeccion * vista * modelo;

        self.mvp_ = mvp;

        let push_constants = vs::PushConstants {
            //mvp: mvp.to_cols_array_2d().into(),
            angle: angle.into(),
        };

        let mut scissor = vulkano::pipeline::graphics::viewport::Scissor::default();
        //        scissor.extent = [*extent.first().unwrap(), *extent.get(1).unwrap()];
        scissor.extent = [extent[0], extent[1]];

        builder
            .begin_render_pass(
                RenderPassBeginInfo {
                    clear_values: vec![Some(clear_color.into())],
                    ..RenderPassBeginInfo::framebuffer(framebuffer)
                },
                SubpassBeginInfo {
                    contents: SubpassContents::Inline,
                    ..Default::default()
                },
            )
            .unwrap()
            .set_viewport(0, [viewport].into_iter().collect())
            .unwrap()
            .set_scissor(0, [scissor].into_iter().collect())
            .unwrap()
            .bind_pipeline_graphics(self.pipeline.clone())
            .unwrap()
            .push_constants(self.pipeline.layout().clone(), 0, push_constants)
            .unwrap()
            .bind_vertex_buffers(0, (self.vertex_buffer.clone(), instance_buffer.clone()))
            .unwrap();

        unsafe {
            builder.draw(self.vertices_activos as u32, 1, 0, 0).unwrap();
        }

        builder.end_render_pass(Default::default()).unwrap();

        let command_buffer = builder.build().unwrap();

        before_future
            .then_execute(self.queue.clone(), command_buffer)
            .unwrap()
            .boxed()
    }
}

// 4. Estado principal de la aplicación
struct App {
    context: VulkanoContext,
    windows: VulkanoWindows,
    triangle_renderer: Option<TriangleRenderer>,

    gui: Option<Gui>,
    // Variables controladas por egui
    rotacion: f32,
    color_fondo: [f32; 3],
    des: f32,
    des2: f32,
    ultimo_print: Instant,
    disparo: bool,
    instancias: Vec<InstanceData>,
    instancias_logica: Vec<InstanciaLogica>,
    arriba_abajo: f32,
}

impl App {
    fn new() -> Self {
        let mut instancias = Vec::new();
        let mut instancias_logica = Vec::new();

        for i in 0..=1 {
            let instancia = InstanceData {
                alternar_color: 0,
                es_disparo: 0,
            };

            let instancia_logica = InstanciaLogica {
                matriz_escala: Mat4::from_scale(Vec3::new(0.5, 0.25, 0.5)),
                matriz_rotacion: Mat4::IDENTITY,
                velocidad: 0.0,
                pos_instancia: [0.0, 0.0],
                tiempo: 0.0,
                id: i,
                tipo_instancia: if i == 0 {
                    TipoInstancia::Jugador
                } else {
                    TipoInstancia::Enemigo
                },
                posicion_final: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            };

            instancias_logica.push(instancia_logica);

            instancias.push(instancia);
        }

        Self {
            context: VulkanoContext::new(VulkanoConfig::default()),
            windows: VulkanoWindows::default(),
            triangle_renderer: None,
            gui: None,
            rotacion: 0.0,
            color_fondo: [0.1, 0.12, 0.15],
            des: 1.0,
            des2: 1.0,
            ultimo_print: Instant::now(),
            disparo: false,
            instancias: instancias,
            instancias_logica: instancias_logica,
            arriba_abajo: 0.0,
            teclas_presionadas: HashSet<KeyCode>,
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gui.is_none() {
            let window_id = self.windows.create_window(
                event_loop,
                &self.context,
                &WindowDescriptor {
                    title: "Triángulo Vulkano + Egui + Winit".to_string(),
                    width: 512.0,
                    height: 512.0,
                    ..Default::default()
                },
                |ci| {
                    ci.image_format = Format::B8G8R8A8_UNORM;
                },
            );
            let renderer = self.windows.get_primary_renderer().unwrap();
            let format = renderer.swapchain_format();
            self.triangle_renderer = Some(TriangleRenderer::new(&self.context, format));

            self.gui = Some(Gui::new(
                event_loop,
                renderer.surface(),
                renderer.graphics_queue(),
                format,
                GuiConfig {
                    allow_srgb_render_target: true,
                    is_overlay: true,
                    ..Default::default()
                },
            ));
            if let Some(window) = self.windows.get_window(window_id) {
                window.request_redraw();
            }
        }
    }
    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(renderer) = self.windows.get_primary_renderer_mut() else {
            return;
        };
        if let Some(gui) = &mut self.gui {
            let _ = gui.update(&event);
        }

        let delta = self.ultimo_print.elapsed();

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                renderer.resize();
            }

            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(key_code),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                let Some(_tri_renderer) = &mut self.triangle_renderer else {
                    return;
                };

                match key_code {
                    KeyCode::ArrowLeft => {
                        //tri_renderer.mover_izquierda = presionado;
                        self.des -= 0.1;
                    }

                    KeyCode::ArrowRight => {
                        //tri_renderer.mover_izquierda = presionado;
                        self.des += 0.1;
                    }
                    KeyCode::KeyA => {
                        //tri_renderer.mover_izquierda = presionado;
                        self.des2 += 0.1;
                    }

                    KeyCode::KeyD => {
                        //tri_renderer.mover_izquierda = presionado;
                        self.des2 -= 0.1;
                    }

                    KeyCode::KeyS => {
                        self.arriba_abajo -= 0.1;
                    }

                    KeyCode::KeyW => {
                        self.arriba_abajo += 0.1;
                    }

                    KeyCode::Space => {
                        self.disparo = !self.disparo;
                    }


                    _ => {}
                }
            }

            WindowEvent::RedrawRequested => {
                let (Some(gui), Some(tri_renderer)) = (&mut self.gui, &mut self.triangle_renderer)
                else {
                    return;
                };
                // Definir interfaz de control
                gui.immediate_ui(|gui| {
                    let ctx = gui.context();

                    egui::Window::new(RichText::new("Control de Escena").size(12.0)).show(
                        &ctx,
                        |ui| {
                            ui.add(
                                egui::Slider::new(&mut self.rotacion, 0.0..=std::f32::consts::TAU)
                                    .text("Rotación"),
                            );
                            ui.horizontal(|ui| {
                                ui.label("Color de fondo:");
                                ui.color_edit_button_rgb(&mut self.color_fondo);
                            });

                            ui.add(egui::Label::new(format!("{} ms", delta.as_secs_f64())));
                            ui.add(egui::Label::new(format!(
                                "{}",
                                self.instancias_logica.len()
                            )));
                        },
                    );
                });

                let before_future = renderer.acquire(None, |_| {}).unwrap();
                let image_view = renderer.swapchain_image_view();

                if let Ok(mut buffer_content) = tri_renderer.vertex_buffer.write() {
                    let mut idx = 0;
                    for (i, (instancia, instancia_logica)) in self
                        .instancias
                        .iter_mut()
                        .zip(self.instancias_logica.iter_mut())
                        .take(INSTANCIAS_MAXIMAS)
                        .enumerate()
                    {
                        //instancia_logica.desplazamiento = (i as f32) * 1.0;
                        instancia_logica.pos_instancia =
                            if i == 0 { [-5.0, 0.0] } else { [3.0, 0.0] };

                        instancia.alternar_color = 0;

                        // (Opcional) Si quieres que los disparos avancen cada frame:
                        if instancia.es_disparo == 1 {
                            instancia_logica.tiempo += delta.as_secs_f32() * 1000.0;
                            instancia_logica.pos_instancia[0] +=
                                instancia_logica.velocidad * instancia_logica.tiempo; // Mueve el disparo hacia arriba
                        }
                        for (contador, v) in tri_renderer.vertices_cpu.iter().enumerate() {
                            if idx < buffer_content.len() {
                                buffer_content[idx] = *v;

                                let mut posicion_final_temp = (tri_renderer.mvp_
                                    * instancia_logica.matriz_escala
                                    * Vec4::new(
                                        v.position[0]
                                            + ((i as f32) * 1.0)
                                            + if instancia.es_disparo == 0 {
                                                if i == 0 {
                                                    self.des2 - 5.0
                                                } else {
                                                    self.des + 2.5
                                                }
                                            } else {
                                                    instancia_logica.pos_instancia[0] - 30.0 
                                            },
                                        v.position[1],
                                        0.0,
                                        1.0,
                                    ))
                                .to_array();

                                if instancia_logica.tipo_instancia == TipoInstancia::Jugador{
                                   posicion_final_temp[1] += self.arriba_abajo;
                                    
                                }

                                buffer_content[idx].posicion_final = posicion_final_temp;

                                instancia_logica.posicion_final[contador] = posicion_final_temp[0];

                                instancia_logica.posicion_final[contador + 1] =
                                    posicion_final_temp[1];

                                idx += 1;
                            }
                        }

                        tri_renderer.vertices_activos = idx as u32;
                    }
                }

                if self.disparo {
                    let instancia = InstanceData {
                        alternar_color: 0,
                        es_disparo: 1,
                    };

                    let mut jugador = None;
                    for instancia_logica in &self.instancias_logica {
                        if instancia_logica.tipo_instancia == TipoInstancia::Jugador {
                            jugador = Some(instancia_logica);
                        }
                    }

                    let instancia_logica = InstanciaLogica {
                        matriz_escala: Mat4::from_scale(Vec3::new(0.075, 0.0225, 0.075)),
                        matriz_rotacion: Mat4::IDENTITY,
                        velocidad: 0.025,
                        pos_instancia: [0.0, 0.0],
                        tiempo: 0.0,
                        id: 6,
                        tipo_instancia: TipoInstancia::Disparo,
                        posicion_final: 
                        /*if let Some(player) = &jugador {
                            println!("{:?}", player.posicion_final);
                            player.posicion_final
                        } else {*/
                            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                        ,
                    };

                    self.instancias.push(instancia);
                    self.instancias_logica.push(instancia_logica);

                    self.disparo = false;
                }
                let mut indices_a_borrar: Vec<usize> = Vec::new();

                // 1. Guarda primero los datos de los objetivos (instancias que NO son disparos)
                let objetivos: Vec<(usize, [f32; 12])> = self
                    .instancias
                    .iter()
                    .zip(self.instancias_logica.iter())
                    .enumerate()
                    .filter(|(_, (inst, log))| inst.es_disparo == 0 && log.id != 0)
                    .map(|(i, (_, log))| (i, log.posicion_final))
                    .collect();

                // 2. Comprueba cada disparo contra los objetivos

                for (i, (instancia, disparo_logica)) in self
                    .instancias
                    .iter()
                    .zip(self.instancias_logica.iter())
                    .enumerate()
                {
                    if instancia.es_disparo == 1 {
                        let mut colisiono = false;

                        for pos_objetivo in &objetivos {
                            // Distancia simple (AABB / radio) entre el disparo y el objetivo en X e Y
                            //let dy = (disparo_logica.posicion_final[1] - pos_objetivo[1]).abs();

                            //&& dy < 0.2
                            let dx = pos_objetivo.1[0] - disparo_logica.posicion_final[2];
                            /*
                                                        println!(
                                                            "{:?},{:?}",
                                                            disparo_logica.posicion_final[0],
                                                            //disparo_logica.posicion_final[1],
                                                            pos_objetivo.1[0],
                                                            //pos_objetivo[1]
                                                        );
                            */
                            //if disparo_logica.posicion_final[0] >= pos_objetivo[0] {
                            if dx < 0.025 {
                                eprintln!("Colisiono");
                                colisiono = true;
                                break;
                            }
                        }

                        if colisiono {
                            indices_a_borrar.push(1);
                            indices_a_borrar.push(i);
                        }
                    }
                }

                // 3. Ahora sí entrará aquí e imprimirá en consola
                for i in indices_a_borrar.into_iter().rev() {
                    eprintln!("ID borrado: {}", self.instancias_logica[i].id);
                    self.instancias_logica.remove(i);
                    self.instancias.remove(i);
                }

                if delta >= Duration::from_millis(17) {
                    //println!("1 {:?}", vec_posiciones1);

                    // println!("2 {:?}", vec_posiciones2);

                    // Reiniciamos el contador para el siguiente segundo
                    //println!("{},", delta.as_millis());
                    self.ultimo_print = Instant::now();
                }

                let after_future = tri_renderer.draw(
                    before_future,
                    image_view.clone(),
                    [
                        self.color_fondo[0],
                        self.color_fondo[1],
                        self.color_fondo[2],
                        1.0,
                    ],
                    self.rotacion,
                    &self.instancias,
                );
                // PASO B: Dibuja la interfaz de egui encima del triángulo
                let after_gui = gui.draw_on_image(after_future, image_view);
                // PASO C: Presenta el resultado final en pantalla
                renderer.present(after_gui, true);

                if let Some(window) = self.windows.get_window(window_id) {
                    window.request_redraw();
                }
            }
            _ => (),
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(renderer) = self.windows.get_primary_renderer() {
            renderer.window().request_redraw();
        }
    }
}
fn main() {
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new();
    event_loop.run_app(&mut app).unwrap();
}
