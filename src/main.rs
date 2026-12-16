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
use winit::event::{KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::WindowId;

use glam::camera::rh::{proj, view};
use glam::{Mat4, Vec3, Vec4};

// 1. Estructura de los vértices del triángulo
#[derive(BufferContents, Vertex, Clone)]
#[repr(C)]
struct MyVertex {
    #[format(R32G32_SFLOAT)]
    position: [f32; 2],
    #[format(R32G32B32_SFLOAT)]
    color: [f32; 3],
}

#[derive(BufferContents, Vertex, Clone, Copy)]
#[repr(C)]
pub struct InstanceData {
    #[format(R32_SFLOAT)]
    pub desplazamiento: f32,
    #[format(R32G32_SFLOAT)]
    pub pos_instancia: [f32; 2],
    #[format(R32_SINT)]
    pub id: i32,
    #[format(R32G32B32A32_SFLOAT)]
    pub posicion_final: [f32; 4],
    #[format(R32_UINT)]
    alternar_color: u32,
     #[format(R32_UINT)]
    es_disparo: u32,
}

// 2. Shaders GLSL compilados automáticamente a SPIR-V
mod vs {
    vulkano_shaders::shader! {
        ty: "vertex",
        src: r"
            #version 450
            layout(location = 0) in vec2 position;
            layout(location = 1) in vec3 color;
            layout(location = 2) in float desplazamiento; // <-- Viene de tu vector de instancias
            layout(location = 3) in vec2 pos_instancia;
            layout(location = 4) in int id;
            layout(location = 5) in vec4 posicion_final;
            layout(location = 6) in uint alternar_color;
            //layout(location = 7) in vec2 escala;


            layout(location = 0) out vec3 v_color;

            // Recibe el ángulo desde Rust (egui)
            layout(push_constant) uniform PushConstants {
                mat4 mvp;
                float angle;
            } pc;

            void main() {

                float s = sin(pc.angle);
                float c = cos(pc.angle);
                mat2 rot = mat2(c, -s, s, c);
                
                

                //if( id == 0 ){

                    vec2 pos = position;

                    pos.x = pos.x + desplazamiento + pos_instancia.x;

                    gl_Position = pc.mvp * vec4( pos * rot, 0.0, 1.0);

                /*}else{

                   gl_Position = pc.mvp * vec4( position * rot, 0.0, 1.0);

                }*/

//                gl_Position = posicion_final;

                if ( alternar_color == 1 ){
                     v_color = vec3(0.0);
                } else v_color = color;

            }
        ",
    }
}

mod fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        src: r"
            #version 450
            layout(location = 0) in vec3 v_color;
            layout(location = 0) out vec4 f_color;

            void main() {
                f_color = vec4(v_color, 1.0);
            }
        ",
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
            },
            MyVertex {
                position: [-0.5, 0.5],
                color: [1.0, 0.0, 0.0],
            },
            MyVertex {
                position: [0.5, 0.5],
                color: [0.0, 0.0, 1.0],
            },
            MyVertex {
                position: [-0.5, -0.5],
                color: [0.0, 0.0, 1.0],
            },
            MyVertex {
                position: [0.5, 0.5],
                color: [0.0, 0.0, 1.0],
            },
            MyVertex {
                position: [0.5, -0.5],
                color: [0.0, 0.0, 1.0],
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
            vertices,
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
            mvp: mvp.to_cols_array_2d().into(),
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
            builder
                .draw(
                    self.vertex_buffer.len() as u32,
                    instance_buffer.len() as u32,
                    0,
                    0,
                )
                .unwrap();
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
    contador_instancias: i32,
    instancias : Vec<InstanceData>
}

impl App {
    fn new() -> Self {
        
        let mut instancias = Vec::new();
        
        for i in 0..=1 {
                    let instancia = InstanceData {
                        desplazamiento: (i as f32) * 1.0,
                        pos_instancia: [0.0,0.0],
                        id: i,
                        posicion_final: [0.0,0.0,0.0,0.0],
                        alternar_color: 0,
                        es_disparo: 0,
                    };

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
            contador_instancias: 0,
            instancias: instancias,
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
                        state: _,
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
                    
                    KeyCode::Space =>{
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
                            
                            ui.add(egui::Label::new(format!("{} ms",delta.as_secs_f64())));
                            ui.add(egui::Label::new(format!("{}",self.contador_instancias)));

                        },
                    );
                });

                let before_future = renderer.acquire(None, |_| {}).unwrap();
                let image_view = renderer.swapchain_image_view();
                
            
                for i in 0..=1 {
                    if let Some(instancia) = self.instancias.get_mut(i) {
                        instancia.desplazamiento = (i as f32) * 1.0;
                        instancia.pos_instancia = if i == 0 {
                            [self.des2 - 2.0, 0.0]
                        } else {
                            [self.des - 1.0, 0.0]
                        };
                        
                        instancia.id = i as i32;
                        instancia.posicion_final = (tri_renderer.mvp_
                            * Vec4::new(
                                tri_renderer.vertices_cpu[i as usize].position[0],
                                tri_renderer.vertices_cpu[i as usize].position[1],
                                0.0,
                                1.0,
                            ))
                        .to_array();
                        instancia.alternar_color = 0;
                        instancia.es_disparo = 0;
                    };

                    //self.contador_instancias += 1;
                }
                
                if self.disparo {
                   
                       let instancia = InstanceData {
                           desplazamiento: 1.0,
                           pos_instancia: [-0.25,0.0],
                           id: 2,
                           posicion_final: (tri_renderer.mvp_
                            * Vec4::new(
                                tri_renderer.vertices_cpu[0].position[0],
                                tri_renderer.vertices_cpu[0].position[1],
                                0.0,
                                1.0,
                            ))
                            .to_array(),
                            alternar_color: 0,
                            es_disparo: 1,
                        };
                        
                        self.instancias.push(instancia); 
                        print!("{},",self.instancias.len());
                        
                        self.disparo = false;
                                     self.contador_instancias += 1;

                }

                let instancia1 = &self.instancias.get(0);
                let instancia2 = &self.instancias.get(1);

                let mut vec_posiciones1 = Vec::new();
                let mut vec_posiciones2 = Vec::new();

                if let Some(inst1) = instancia1 {
                    if let Some(inst2) = instancia2 {
                        for vertice in tri_renderer.vertices_cpu.clone() {
                            let mut position1 = vertice.position;
                            position1[0] =
                                vertice.position[0] + inst1.desplazamiento + inst1.pos_instancia[0];
                            let gl_position1 =
                                tri_renderer.mvp_ * Vec4::new(position1[0], position1[1], 0.0, 1.0);

                            vec_posiciones1.push(gl_position1);

                            let mut position2 = vertice.position;
                            position2[0] =
                                vertice.position[0] + inst2.desplazamiento + inst2.pos_instancia[0];
                            let gl_position2 =
                                tri_renderer.mvp_ * Vec4::new(position2[0], position2[1], 0.0, 1.0);

                            vec_posiciones2.push(gl_position2);

                            // Verificamos si ha pasado 1 segundo sin bloquear el renderizado
                            /*
                            if gl_position1[0] <= gl_position2[0]
                                && gl_position1[1] >= gl_position2[1]
                            {
                                println!("Chocaron");
                                println!("1 {}{}", gl_position1[0], gl_position1[1]);
                                println!("2 {}{}", gl_position2[0], gl_position2[1]);
                            }*/
                        }
                    }
                }

                let pos1 = (vec_posiciones1[2].x, vec_posiciones1[5].x);

                let pos2 = (vec_posiciones2[0].x, vec_posiciones2[1].x);

                if (pos2.0 <= pos1.0) || (pos2.1 <= pos1.1) {
                    self.instancias[0].alternar_color = 1;
                }
                
                

                if delta >= Duration::from_millis(17) {
                    //println!("1 {:?}", vec_posiciones1);

                    // println!("2 {:?}", vec_posiciones2);

                    // Reiniciamos el contador para el siguiente segundo
                    print!("{},",delta.as_millis());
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
