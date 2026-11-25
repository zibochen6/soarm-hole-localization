from ultralytics.models.yolo.pose import PosePredictor


class OrinPosePredictor(PosePredictor):
    """Reserve the dynamic engine output for every supported first-pass and crop shape."""

    def setup_model(self, model=None, verbose=True):
        super().setup_model(model, verbose=verbose)
        backend = self.model
        if not backend.engine or not backend.dynamic:
            return
        context = backend.context
        original_shape = tuple(context.get_tensor_shape('images'))
        maximum = tuple(backend.model.get_tensor_profile_shape('images', 0)[2])
        context.set_input_shape('images', maximum)
        for name in backend.output_names:
            binding = backend.bindings[name]
            binding.data.resize_(tuple(context.get_tensor_shape(name)))
            # A larger crop must not leave execute_v2 pointing to a released Torch storage.
            pointer = binding.data.data_ptr()
            backend.bindings[name] = binding._replace(ptr=pointer)
            backend.binding_addrs[name] = pointer
        context.set_input_shape('images', original_shape)
        for name in backend.output_names:
            backend.bindings[name].data.resize_(tuple(context.get_tensor_shape(name)))
