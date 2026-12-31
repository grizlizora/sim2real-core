//! Public library surface of sim2real-cli for SHM ring & CDR_LE codec integration tests.

#[cfg(feature = "grpc")]
pub mod grpc_svc;
pub mod params_io;
pub mod proto_ext;
pub mod report;
pub mod serve;
pub mod sha256;
pub mod shm_ring;
pub mod udp_codec;
pub mod ws_codec;
pub mod ws_http;
