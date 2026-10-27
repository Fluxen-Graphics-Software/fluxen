use motionforge_core::{ScalarType, TensorLayout};
use motionforge_gpu::{
    HostTensorPayload, RenderGraph, TensorDescriptor, TensorMemory, TensorResource, TensorShape,
};

fn descriptor() -> TensorDescriptor {
    TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 2, 1]),
        layout: TensorLayout::NHWC,
        strides: vec![8, 8, 4, 4],
        alignment: 4,
        memory: TensorMemory::Host,
    }
}

#[test]
fn host_payload_validates_shape_and_byte_length() {
    let mut graph = RenderGraph::new();
    let tensor = graph
        .import_tensor(TensorResource::new("input", descriptor()))
        .unwrap();
    let payload =
        HostTensorPayload::new(tensor, descriptor(), vec![0; 8]).expect("valid host payload");
    assert_eq!(payload.tensor().index(), 0);
    assert_eq!(payload.bytes().len(), 8);
}

#[test]
fn host_payload_rejects_non_host_memory_and_wrong_length() {
    let mut graph = RenderGraph::new();
    let tensor = graph
        .import_tensor(TensorResource::new("input", descriptor()))
        .unwrap();
    let wrong_length = HostTensorPayload::new(tensor, descriptor(), vec![0; 4]);
    assert!(wrong_length.is_err());

    let device_descriptor = TensorDescriptor {
        memory: TensorMemory::ProviderDevice,
        ..descriptor()
    };
    let device_payload = HostTensorPayload::new(tensor, device_descriptor, vec![0; 8]);
    assert!(device_payload.is_err());
}
