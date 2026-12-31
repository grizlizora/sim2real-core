//! Live loopback integration tests for optional `--features zenoh` and `--features grpc` (C1).

#[cfg(any(feature = "zenoh", feature = "grpc"))]
fn sample_step_input() -> sim2real_core::ControlStepInput {
    sim2real_core::ControlStepInput {
        dt: 0.001, pos_t: [0.001, 0.0], vel_t: [0.02, -0.01],
        target_pos_t: [0.004, 0.001], target_vel_t: [0.03, 0.0],
        indent_n: 0.00014, vel_n: 0.0, target_force_n: 0.75, meas_force_n: 0.72,
        meas_force_t: [0.15, -0.04], temperature_c: 26.0,
        tactile: sim2real_core::TactileSample {
            c_norm: 0.72, c_shear: [0.15, -0.04], edge_ratio: 0.14, hf_energy: 0.08, lf_energy: 1.0,
        },
        contact_active: 1,
    }
}

#[cfg(any(feature = "zenoh", feature = "grpc"))]
fn assert_valid_output_wire(bytes: &[u8]) {
    assert_eq!(bytes.len(), 152, "ControlStepOutput wire must be 152 bytes");
    let fn_cmd = f64::from_le_bytes(bytes[0..8].try_into().expect("8B fn"));
    let ft_x = f64::from_le_bytes(bytes[8..16].try_into().expect("8B fx"));
    let ft_y = f64::from_le_bytes(bytes[16..24].try_into().expect("8B fy"));
    let probing = bytes[136];
    let lex = bytes[137];
    let pass_v = f64::from_le_bytes(bytes[144..152].try_into().expect("8B pv"));
    assert!(probing <= 1, "probing_active invalid: {probing}");
    assert!(lex <= 4, "lex_level invalid: {lex}");
    assert!(fn_cmd.is_finite() && fn_cmd > 0.0, "cmd_force_n invalid: {fn_cmd}");
    assert!(ft_x.is_finite() && ft_y.is_finite(), "cmd_force_t not finite");
    assert_eq!(pass_v, 0.0, "passivity violation must be 0.0");
}

#[cfg(feature = "zenoh")]
#[test]
fn live_zenoh_loopback_cdr_le_188b_to_152b_roundtrip() {
    use core::sync::atomic::{AtomicBool, Ordering};
    use sim2real_cli::proto_ext::{encode_cdr_le_input, spawn_zenoh_worker_with_config};
    use std::net::TcpListener;
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    let ep = {
        let l = TcpListener::bind("127.0.0.1:0").expect("ephemeral port");
        format!("tcp/127.0.0.1:{}", l.local_addr().expect("addr").port())
    };
    let srv_json = format!(
        r#"{{"mode":"peer","listen":{{"endpoints":["{ep}"]}},"scouting":{{"multicast":{{"enabled":false}},"gossip":{{"enabled":false}}}}}}"#
    );
    let cli_json = format!(
        r#"{{"mode":"peer","connect":{{"endpoints":["{ep}"]}},"scouting":{{"multicast":{{"enabled":false}},"gossip":{{"enabled":false}}}}}}"#
    );
    let srv_cfg = zenoh::Config::from_json5(&srv_json).expect("srv zenoh cfg");
    let cli_cfg = zenoh::Config::from_json5(&cli_json).expect("cli zenoh cfg");

    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let handle = spawn_zenoh_worker_with_config(srv_cfg, Some(tx), Arc::clone(&stop)).expect("spawn zenoh");
    rx.recv_timeout(Duration::from_secs(5)).expect("ready timeout").expect("zenoh worker init");

    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build().expect("rt");
    rt.block_on(async move {
        let sess = zenoh::open(cli_cfg).await.expect("client open");
        let sub_out = sess.declare_subscriber("sim2real/out").await.expect("sub out");
        let pub_in = sess.declare_publisher("sim2real/in").await.expect("pub in");
        tokio::time::sleep(Duration::from_millis(120)).await;

        // Negative: malformed payload ignored without crashing worker.
        pub_in.put(&[0xDE, 0xAD, 0xBE, 0xEF][..]).await.expect("bad put");
        let wire_in = encode_cdr_le_input(&sample_step_input());
        let mut got = None;
        for _ in 0..10 {
            pub_in.put(&wire_in[..]).await.expect("put valid");
            if let Ok(Ok(sample)) = tokio::time::timeout(Duration::from_millis(250), sub_out.recv_async()).await {
                got = Some(sample.payload().to_bytes().into_owned());
                break;
            }
        }
        let reply = got.expect("did not receive 152B reply on sim2real/out");
        assert_valid_output_wire(&reply);
        let _ = sess.close().await;
    });
    stop.store(true, Ordering::Relaxed);
    handle.join().expect("zenoh worker join");
}

#[cfg(feature = "grpc")]
#[test]
fn live_tonic_grpc_unary_step_roundtrip_and_negative_codes() {
    use core::sync::atomic::{AtomicBool, Ordering};
    use sim2real_cli::grpc_svc::{spawn_tonic_server, RawWireCodec};
    use sim2real_cli::proto_ext::encode_cdr_le_input;
    use std::sync::Arc;
    use std::time::Duration;
    use tonic::codegen::http::uri::PathAndQuery;

    let stop = Arc::new(AtomicBool::new(false));
    let (addr, handle) = spawn_tonic_server("127.0.0.1".to_string(), 0, Arc::clone(&stop)).expect("spawn grpc");
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build().expect("rt");
    rt.block_on(async move {
        let endpoint = format!("http://{addr}");
        let mut ch = None;
        for _ in 0..20 {
            if let Ok(c) = tonic::transport::Endpoint::from_shared(endpoint.clone()).expect("uri").connect().await {
                ch = Some(c);
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let mut client = tonic::client::Grpc::new(ch.expect("grpc connect"));
        client.ready().await.expect("grpc ready");
        let path_step = PathAndQuery::from_static("/sim2real.Control/Step");
        let req = tonic::Request::new(encode_cdr_le_input(&sample_step_input()).to_vec());
        let resp = client.unary(req, path_step.clone(), RawWireCodec).await.expect("unary Step ok");
        assert_valid_output_wire(&resp.into_inner());

        // Negative 1: malformed payload -> INVALID_ARGUMENT.
        client.ready().await.expect("ready 2");
        let bad = client.unary(tonic::Request::new(vec![1u8; 10]), path_step, RawWireCodec).await;
        assert_eq!(bad.expect_err("must reject 10B").code(), tonic::Code::InvalidArgument);

        // Negative 2: unknown RPC path -> UNIMPLEMENTED.
        client.ready().await.expect("ready 3");
        let unk = client.unary(tonic::Request::new(vec![]), PathAndQuery::from_static("/sim2real.Control/Nope"), RawWireCodec).await;
        assert_eq!(unk.expect_err("must reject unknown RPC").code(), tonic::Code::Unimplemented);
    });
    stop.store(true, Ordering::Relaxed);
    handle.join().expect("grpc worker join");
}
