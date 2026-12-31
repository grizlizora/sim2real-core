//! Prost-free manual tonic HTTP/2 gRPC service `/sim2real.Control/Step` (zero external protoc).
//! Synchronous ephemeral port binding via `TcpIncoming::from_listener` returning `(SocketAddr, JoinHandle)`.

#![cfg(feature = "grpc")]

use crate::proto_ext::{decode_cdr_le_input, encode_output_le};
use crate::udp_codec::parse_udp_binary;
use bytes::{Buf, BufMut};
use core::sync::atomic::{AtomicBool, Ordering};
use sim2real_core::{CoreConfig, CoreController};
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;
use tonic::body::BoxBody;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::codegen::{http, Service};
use tonic::server::{Grpc, NamedService, UnaryService};
use tonic::transport::server::TcpIncoming;
use tonic::{Request, Response, Status};

#[derive(Debug, Default, Clone, Copy)]
pub struct RawWireCodec;

impl Encoder for RawWireCodec {
    type Item = Vec<u8>;
    type Error = Status;
    fn encode(&mut self, item: Self::Item, dst: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
        dst.put_slice(&item);
        Ok(())
    }
}

impl Decoder for RawWireCodec {
    type Item = Vec<u8>;
    type Error = Status;
    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Self::Item>, Self::Error> {
        let len = src.remaining();
        let mut out = vec![0u8; len];
        src.copy_to_slice(&mut out);
        Ok(Some(out))
    }
}

impl Codec for RawWireCodec {
    type Encode = Vec<u8>;
    type Decode = Vec<u8>;
    type Encoder = Self;
    type Decoder = Self;
    fn encoder(&mut self) -> Self::Encoder { Self }
    fn decoder(&mut self) -> Self::Decoder { Self }
}

#[derive(Debug, Clone)]
struct ControlGrpcService {
    ctrl: Arc<Mutex<CoreController>>,
}

impl NamedService for ControlGrpcService {
    const NAME: &'static str = "sim2real.Control";
}

impl UnaryService<Vec<u8>> for ControlGrpcService {
    type Response = Vec<u8>;
    type Future = Pin<Box<dyn Future<Output = Result<Response<Self::Response>, Status>> + Send>>;

    fn call(&mut self, req: Request<Vec<u8>>) -> Self::Future {
        let bytes = req.into_inner();
        let ctrl = Arc::clone(&self.ctrl);
        Box::pin(async move {
            let inp = decode_cdr_le_input(&bytes)
                .or_else(|| parse_udp_binary(&bytes))
                .ok_or_else(|| Status::invalid_argument("expected 184B binary or 188B CDR_LE ControlStepInput"))?;
            let mut guard = ctrl.lock().map_err(|_| Status::internal("controller lock poisoned"))?;
            Ok(Response::new(encode_output_le(&guard.step(&inp)).to_vec()))
        })
    }
}

impl Service<http::Request<BoxBody>> for ControlGrpcService {
    type Response = http::Response<BoxBody>;
    type Error = core::convert::Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> { Poll::Ready(Ok(())) }

    fn call(&mut self, req: http::Request<BoxBody>) -> Self::Future {
        let svc = self.clone();
        Box::pin(async move {
            if req.uri().path() == "/sim2real.Control/Step" {
                Ok(Grpc::new(RawWireCodec).unary(svc, req).await)
            } else {
                Ok(Status::unimplemented("use /sim2real.Control/Step").into_http())
            }
        })
    }
}

pub fn spawn_tonic_server(
    bind: String, port: u16, stop: Arc<AtomicBool>,
) -> Result<(SocketAddr, std::thread::JoinHandle<()>), String> {
    spawn_tonic_server_with_config(bind, port, stop, CoreConfig::nominal())
}

pub fn spawn_tonic_server_with_config(
    bind: String, port: u16, stop: Arc<AtomicBool>, core_cfg: CoreConfig,
) -> Result<(SocketAddr, std::thread::JoinHandle<()>), String> {
    let std_listener = std::net::TcpListener::bind((bind.as_str(), port))
        .map_err(|e| format!("grpc bind {bind}:{port}: {e}"))?;
    std_listener.set_nonblocking(true).map_err(|e| format!("grpc nonblocking: {e}"))?;
    let local_addr = std_listener.local_addr().map_err(|e| format!("grpc local_addr: {e}"))?;
    let handle = std::thread::spawn(move || {
        let Ok(rt) = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build() else { return };
        rt.block_on(async move {
            let Ok(tokio_l) = tokio::net::TcpListener::from_std(std_listener) else { return };
            let Ok(incoming) = TcpIncoming::from_listener(tokio_l, true, None) else { return };
            let svc = ControlGrpcService { ctrl: Arc::new(Mutex::new(CoreController::new(core_cfg))) };
            let shutdown = async move {
                while !stop.load(Ordering::Relaxed) { tokio::time::sleep(Duration::from_millis(25)).await; }
            };
            let _ = tonic::transport::Server::builder().add_service(svc).serve_with_incoming_shutdown(incoming, shutdown).await;
        });
    });
    Ok((local_addr, handle))
}
