//! 表示バックエンド（`winit`/`wgpu` ネイティブウィンドウ・フルスクリーン投影・ANSI ターミナル・ヘッドレス）。

use std::io::Write;
use std::sync::Arc;

use asciikai_core::{AsciiGrid, CellDiff, CoreError, Result};
use asciikai_render::glyphs::{
    ATLAS_COLS, ATLAS_HEIGHT, ATLAS_ROWS, ATLAS_WIDTH, build_glyph_atlas_r8, glyph_index,
};
use asciikai_render::{DirtyRange, coalesce_dirty_ranges, format_ansi_frame};
use bytemuck::{Pod, Zeroable};
use clap::ValueEnum;
use tracing::{info, warn};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

/// 選択可能な表示バックエンド種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DisplayMode {
    /// `winit` + `wgpu` ネイティブウィンドウ（展示・プロジェクター投影優先）。
    Wgpu,
    /// 24-bit ANSI カラーのターミナル直接描画。
    Terminal,
    /// GUI なし（ベンチマーク・CI・ヘッドレス検証用）。
    Headless,
}

/// 展示運用向けのランタイム操作コマンド（キーボードショートカット）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeCommand {
    /// デバッグオーバーレイ表示のトグル（`D`）。
    ToggleDebugOverlay,
    /// 服装テーマを次のプリセットへ切替（`T`）。
    CycleTheme,
    /// 設定・テーマファイルのホットリロード（`R`）。
    ReloadConfig,
}

/// GPU インスタンスバッファ 1 セル分のデータ（8 バイト、差分転送最適化用）。
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq, Eq)]
pub struct GpuCellInstance {
    /// グリフアトラス内の文字インデックス (`0..95`)。
    pub glyph_index: u32,
    /// パック済み RGB8 色 (`0x00RRGGBB`)。
    pub color_rgb: u32,
}

impl GpuCellInstance {
    /// `AsciiCell` からコンパクトな GPU インスタンス表現を生成する。
    pub const fn from_cell(ch: char, rgb: [u8; 3]) -> Self {
        let color_rgb = ((rgb[0] as u32) << 16) | ((rgb[1] as u32) << 8) | (rgb[2] as u32);
        Self {
            glyph_index: glyph_index(ch),
            color_rgb,
        }
    }
}

/// WGSL シェーダ向けグリッド・アトラスユニフォーム。
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GridUniform {
    grid_width: u32,
    grid_height: u32,
    atlas_cols: u32,
    atlas_rows: u32,
}

/// `wgpu` Live-ASCII インスタンス描画用 WGSL シェーダ。
pub const ASCII_WGSL_SHADER: &str = r#"
struct GridUniform {
    grid_width: u32,
    grid_height: u32,
    atlas_cols: u32,
    atlas_rows: u32,
};

@group(0) @binding(0) var<uniform> grid: GridUniform;
@group(0) @binding(1) var glyph_tex: texture_2d<f32>;
@group(0) @binding(2) var glyph_sampler: sampler;

struct InstanceInput {
    @location(0) glyph_index: u32,
    @location(1) color_rgb: u32,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
    inst: InstanceInput,
) -> VertexOutput {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let corner = corners[vid];

    let col = iid % grid.grid_width;
    let row = iid / grid.grid_width;

    let cell_w = 2.0 / f32(grid.grid_width);
    let cell_h = 2.0 / f32(grid.grid_height);
    let ndc_x = -1.0 + (f32(col) + corner.x) * cell_w;
    let ndc_y = 1.0 - (f32(row) + corner.y) * cell_h;

    let g_col = inst.glyph_index % grid.atlas_cols;
    let g_row = inst.glyph_index / grid.atlas_cols;
    let u = (f32(g_col) + corner.x) / f32(grid.atlas_cols);
    let v = (f32(g_row) + corner.y) / f32(grid.atlas_rows);

    let r = f32((inst.color_rgb >> 16u) & 255u) / 255.0;
    let g = f32((inst.color_rgb >> 8u) & 255u) / 255.0;
    let b = f32(inst.color_rgb & 255u) / 255.0;

    var out: VertexOutput;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = vec2<f32>(u, v);
    out.color = vec3<f32>(r, g, b);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let mask = textureSample(glyph_tex, glyph_sampler, in.uv).r;
    // sRGB サーフェス向けに深い黒背景と正確な sRGB -> Linear 変換を適用する
    let bg = vec3<f32>(0.002, 0.0025, 0.004);
    let fg_linear = pow(in.color, vec3<f32>(2.2));
    let rgb = mix(bg, fg_linear, mask);
    return vec4<f32>(rgb, 1.0);
}
"#;

/// GPU インスタンス配列の CPU ミラーを保持し、差分セルだけを反映するバッファ管理構造体。
#[derive(Debug, Clone)]
pub struct CellInstanceBuffer {
    width: usize,
    height: usize,
    instances: Vec<GpuCellInstance>,
}

impl CellInstanceBuffer {
    /// 指定グリッドサイズで空白インスタンスバッファを初期化する。
    pub fn new(width: usize, height: usize) -> Self {
        let blank = GpuCellInstance::from_cell(' ', [0, 0, 0]);
        Self {
            width,
            height,
            instances: vec![blank; width * height],
        }
    }

    /// 差分セルのみを CPU ミラーへ反映し、GPU へ部分転送すべき連続区間を返す。
    pub fn apply_diffs(&mut self, diffs: &[CellDiff]) -> Vec<DirtyRange> {
        for diff in diffs {
            if diff.col < self.width && diff.row < self.height {
                let idx = diff.row * self.width + diff.col;
                self.instances[idx] = GpuCellInstance::from_cell(diff.cell.ch, diff.cell.color);
            }
        }
        coalesce_dirty_ranges(diffs, self.width)
    }

    /// 指定区間に対応する生バイトスライスとバッファ先頭オフセット（バイト）を返す。
    pub fn range_bytes(&self, range: DirtyRange) -> (u64, &[u8]) {
        let elem_size = std::mem::size_of::<GpuCellInstance>();
        let offset = (range.start_index * elem_size) as u64;
        let slice = &self.instances[range.start_index..(range.start_index + range.len)];
        (offset, bytemuck::cast_slice(slice))
    }

    /// 全インスタンスの生バイト列を参照する（初回アップロード用）。
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.instances)
    }

    /// 総インスタンス数を返す。
    pub fn len(&self) -> usize {
        self.instances.len()
    }
}

/// `wgpu` サーフェスと Live-ASCII インスタンス描画パイプライン。
struct WgpuState {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface_config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    instance_buffer: wgpu::Buffer,
    cpu_instances: CellInstanceBuffer,
}

impl WgpuState {
    fn new(window: Arc<Window>, grid_width: usize, grid_height: usize) -> Result<Self> {
        let size = window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window)
            .map_err(|e| CoreError::Render(format!("failed to create wgpu surface: {e}")))?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| CoreError::Render("no compatible GPU adapter found".to_string()))?;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("asciikai-device"),
                required_features: wgpu::Features::empty(),
                required_limits:
                    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| CoreError::Render(format!("failed to request wgpu device: {e}")))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| CoreError::Render("surface has no supported formats".to_string()))?;

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let atlas_bytes = build_glyph_atlas_r8();
        let atlas_size = wgpu::Extent3d {
            width: ATLAS_WIDTH,
            height: ATLAS_HEIGHT,
            depth_or_array_layers: 1,
        };
        let atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ascii-glyph-atlas"),
            size: atlas_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &atlas_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ATLAS_WIDTH),
                rows_per_image: Some(ATLAS_HEIGHT),
            },
            atlas_size,
        );
        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ascii-glyph-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let uniform = GridUniform {
            grid_width: grid_width as u32,
            grid_height: grid_height as u32,
            atlas_cols: ATLAS_COLS,
            atlas_rows: ATLAS_ROWS,
        };
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ascii-grid-uniform"),
            size: std::mem::size_of::<GridUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(&uniform));

        let cpu_instances = CellInstanceBuffer::new(grid_width, grid_height);
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ascii-cell-instances"),
            size: cpu_instances.as_bytes().len() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&instance_buffer, 0, cpu_instances.as_bytes());

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ascii-bind-group-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ascii-bind-group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&atlas_sampler),
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ascii-wgsl-shader"),
            source: wgpu::ShaderSource::Wgsl(ASCII_WGSL_SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ascii-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ascii-render-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<GpuCellInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Uint32, 1 => Uint32],
                }],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Ok(Self {
            surface,
            device,
            queue,
            surface_config,
            pipeline,
            bind_group,
            instance_buffer,
            cpu_instances,
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.surface_config.width = width;
            self.surface_config.height = height;
            self.surface.configure(&self.device, &self.surface_config);
        }
    }

    fn upload_diffs(&mut self, diffs: &[CellDiff]) -> usize {
        let ranges = self.cpu_instances.apply_diffs(diffs);
        let mut uploaded_bytes = 0_usize;
        for range in ranges {
            let (offset, bytes) = self.cpu_instances.range_bytes(range);
            self.queue
                .write_buffer(&self.instance_buffer, offset, bytes);
            uploaded_bytes += bytes.len();
        }
        uploaded_bytes
    }

    fn draw(&mut self) -> Result<()> {
        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.surface_config);
                return Ok(());
            }
            Err(err) => return Err(CoreError::Render(format!("surface error: {err}"))),
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ascii-render-encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ascii-render-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.002,
                            g: 0.0025,
                            b: 0.004,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_vertex_buffer(0, self.instance_buffer.slice(..));
            pass.draw(0..6, 0..self.cpu_instances.len() as u32);
        }
        self.queue.submit(Some(encoder.finish()));
        frame.present();
        Ok(())
    }
}

/// `winit` + `wgpu` ネイティブウィンドウイベントループを起動する（展示向けショートカット対応）。
pub fn run_wgpu_window<F, C>(
    grid_width: usize,
    grid_height: usize,
    fullscreen: bool,
    step_frame: F,
    on_command: C,
) -> Result<()>
where
    F: FnMut() -> Result<Option<Vec<CellDiff>>>,
    C: FnMut(RuntimeCommand),
{
    struct App<F, C> {
        grid_width: usize,
        grid_height: usize,
        fullscreen: bool,
        window: Option<Arc<Window>>,
        gpu: Option<WgpuState>,
        step_frame: F,
        on_command: C,
        fatal: Option<CoreError>,
    }

    impl<F, C> ApplicationHandler for App<F, C>
    where
        F: FnMut() -> Result<Option<Vec<CellDiff>>>,
        C: FnMut(RuntimeCommand),
    {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            if self.window.is_some() {
                return;
            }
            let mut attrs = Window::default_attributes()
                .with_title("asciikai — Live-ASCII Media Art")
                .with_inner_size(LogicalSize::new(1280.0, 720.0));
            if self.fullscreen {
                attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
            }
            match event_loop.create_window(attrs) {
                Ok(win) => {
                    let win = Arc::new(win);
                    match WgpuState::new(Arc::clone(&win), self.grid_width, self.grid_height) {
                        Ok(gpu) => {
                            info!(
                                grid_width = self.grid_width,
                                grid_height = self.grid_height,
                                fullscreen = self.fullscreen,
                                "winit/wgpu display initialized (F: fullscreen, D: debug HUD, T: theme, R: reload, Esc/Q: quit)"
                            );
                            win.request_redraw();
                            self.window = Some(win);
                            self.gpu = Some(gpu);
                        }
                        Err(err) => {
                            self.fatal = Some(err);
                            event_loop.exit();
                        }
                    }
                }
                Err(err) => {
                    self.fatal = Some(CoreError::Render(format!("failed to create window: {err}")));
                    event_loop.exit();
                }
            }
        }

        fn window_event(
            &mut self,
            event_loop: &ActiveEventLoop,
            _id: WindowId,
            event: WindowEvent,
        ) {
            match event {
                WindowEvent::CloseRequested => event_loop.exit(),
                WindowEvent::Resized(new_size) => {
                    if let Some(gpu) = &mut self.gpu {
                        gpu.resize(new_size.width, new_size.height);
                    }
                }
                WindowEvent::KeyboardInput {
                    event:
                        KeyEvent {
                            physical_key: PhysicalKey::Code(code),
                            state: ElementState::Pressed,
                            ..
                        },
                    ..
                } => match code {
                    KeyCode::Escape | KeyCode::KeyQ => event_loop.exit(),
                    KeyCode::KeyF | KeyCode::F11 => {
                        if let Some(win) = &self.window {
                            self.fullscreen = !self.fullscreen;
                            win.set_fullscreen(
                                self.fullscreen.then_some(Fullscreen::Borderless(None)),
                            );
                        }
                    }
                    KeyCode::KeyD => (self.on_command)(RuntimeCommand::ToggleDebugOverlay),
                    KeyCode::KeyT => (self.on_command)(RuntimeCommand::CycleTheme),
                    KeyCode::KeyR => (self.on_command)(RuntimeCommand::ReloadConfig),
                    _ => {}
                },
                WindowEvent::RedrawRequested => match (self.step_frame)() {
                    Ok(Some(diffs)) => {
                        if let Some(gpu) = &mut self.gpu {
                            let _ = gpu.upload_diffs(&diffs);
                            if let Err(err) = gpu.draw() {
                                warn!(error = %err, "wgpu draw error");
                            }
                        }
                        if let Some(win) = &self.window {
                            win.request_redraw();
                        }
                    }
                    Ok(None) => event_loop.exit(),
                    Err(err) => {
                        self.fatal = Some(err);
                        event_loop.exit();
                    }
                },
                _ => {}
            }
        }
    }

    let event_loop = EventLoop::new()
        .map_err(|e| CoreError::Render(format!("failed to create winit event loop: {e}")))?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App {
        grid_width,
        grid_height,
        fullscreen,
        window: None,
        gpu: None,
        step_frame,
        on_command,
        fatal: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| CoreError::Render(format!("winit event loop failed: {e}")))?;

    if let Some(err) = app.fatal {
        return Err(err);
    }
    Ok(())
}

/// ターミナルへ TrueColor ANSI Live-ASCII を描画する。
pub fn present_terminal_frame(grid: &AsciiGrid) -> Result<()> {
    let mut stdout = std::io::stdout().lock();
    let rendered = format_ansi_frame(grid);
    stdout
        .write_all(rendered.as_bytes())
        .and_then(|()| stdout.flush())
        .map_err(|e| CoreError::Render(format!("terminal write failed: {e}")))
}

#[cfg(test)]
mod tests {
    use asciikai_core::AsciiCell;

    use super::*;

    #[test]
    fn cell_instance_buffer_uploads_only_dirty_byte_ranges() {
        let mut buf = CellInstanceBuffer::new(10, 4);
        let diffs = vec![
            CellDiff {
                col: 2,
                row: 1,
                cell: AsciiCell {
                    ch: '#',
                    color: [255, 128, 64],
                },
            },
            CellDiff {
                col: 3,
                row: 1,
                cell: AsciiCell {
                    ch: '@',
                    color: [10, 20, 30],
                },
            },
            CellDiff {
                col: 8,
                row: 2,
                cell: AsciiCell {
                    ch: '*',
                    color: [200, 200, 200],
                },
            },
        ];

        let ranges = buf.apply_diffs(&diffs);
        assert_eq!(ranges.len(), 2);

        let (off0, bytes0) = buf.range_bytes(ranges[0]);
        assert_eq!(off0, (12 * std::mem::size_of::<GpuCellInstance>()) as u64);
        assert_eq!(bytes0.len(), 2 * std::mem::size_of::<GpuCellInstance>());

        let (off1, bytes1) = buf.range_bytes(ranges[1]);
        assert_eq!(off1, (28 * std::mem::size_of::<GpuCellInstance>()) as u64);
        assert_eq!(bytes1.len(), std::mem::size_of::<GpuCellInstance>());
    }

    #[test]
    fn wgsl_shader_contains_required_entry_points() {
        assert!(ASCII_WGSL_SHADER.contains("fn vs_main"));
        assert!(ASCII_WGSL_SHADER.contains("fn fs_main"));
        assert!(ASCII_WGSL_SHADER.contains("textureSample"));
    }
}
