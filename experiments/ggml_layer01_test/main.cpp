#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>


namespace
{
struct Model
{
    ggml_context* context = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;

    ggml_tensor* weight0 = nullptr;
ggml_tensor* bias0 = nullptr;

ggml_tensor* weight1 = nullptr;
ggml_tensor* bias1 = nullptr;
};


std::vector<float> readFloatFile(
    const std::string& path,
    std::size_t expectedElements)
{
    std::ifstream file(
        path,
        std::ios::binary | std::ios::ate);

    if (!file)
    {
        throw std::runtime_error(
            "Could not open input file: " + path);
    }

    const std::streamsize fileSize =
        file.tellg();

    const std::size_t expectedBytes =
        expectedElements * sizeof(float);

    if (fileSize !=
        static_cast<std::streamsize>(expectedBytes))
    {
        throw std::runtime_error(
            "Unexpected input size. Expected " +
            std::to_string(expectedBytes) +
            " bytes, found " +
            std::to_string(fileSize));
    }

    file.seekg(0, std::ios::beg);

    std::vector<float> data(expectedElements);

    if (!file.read(
            reinterpret_cast<char*>(data.data()),
            static_cast<std::streamsize>(expectedBytes)))
    {
        throw std::runtime_error(
            "Failed reading input file");
    }

    return data;
}


void writeFloatFile(
    const std::string& path,
    const std::vector<float>& data)
{
    std::ofstream file(
        path,
        std::ios::binary);

    if (!file)
    {
        throw std::runtime_error(
            "Could not create output file: " + path);
    }

    file.write(
        reinterpret_cast<const char*>(data.data()),
        static_cast<std::streamsize>(
            data.size() * sizeof(float)));

    if (!file)
    {
        throw std::runtime_error(
            "Failed writing output file");
    }
}


bool loadModel(
    const std::string& modelPath,
    Model& model)
{
    ggml_context* temporaryContext = nullptr;

    const gguf_init_params ggufParameters = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &temporaryContext,
    };

    gguf_context* ggufContext =
        gguf_init_from_file(
            modelPath.c_str(),
            ggufParameters);

    if (ggufContext == nullptr ||
        temporaryContext == nullptr)
    {
        std::cerr
            << "Failed loading GGUF file: "
            << modelPath
            << '\n';

        return false;
    }

    model.backend =
        ggml_backend_init_by_type(
            GGML_BACKEND_DEVICE_TYPE_CPU,
            nullptr);

    if (model.backend == nullptr)
    {
        std::cerr
            << "Could not initialize CPU backend\n";

        gguf_free(ggufContext);
        ggml_free(temporaryContext);

        return false;
    }

    const int64_t tensorCount =
        gguf_get_n_tensors(ggufContext);

    const ggml_init_params modelParameters = {
        /* .mem_size = */
        ggml_tensor_overhead() *
            static_cast<std::size_t>(tensorCount),

        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };

    model.context =
        ggml_init(modelParameters);

    if (model.context == nullptr)
    {
        std::cerr
            << "Could not initialize model context\n";

        ggml_backend_free(model.backend);
        gguf_free(ggufContext);
        ggml_free(temporaryContext);

        return false;
    }

    for (int64_t index = 0;
         index < tensorCount;
         ++index)
    {
        const char* name =
            gguf_get_tensor_name(
                ggufContext,
                index);

        ggml_tensor* source =
            ggml_get_tensor(
                temporaryContext,
                name);

        if (source == nullptr)
        {
            std::cerr
                << "Missing source tensor: "
                << name
                << '\n';

            return false;
        }

        ggml_tensor* destination =
            ggml_dup_tensor(
                model.context,
                source);

        ggml_set_name(
            destination,
            name);
    }

    model.buffer =
        ggml_backend_alloc_ctx_tensors(
            model.context,
            model.backend);

    if (model.buffer == nullptr)
    {
        std::cerr
            << "Could not allocate model tensor buffer\n";

        return false;
    }

    for (ggml_tensor* destination =
             ggml_get_first_tensor(model.context);
         destination != nullptr;
         destination =
             ggml_get_next_tensor(
                 model.context,
                 destination))
    {
        const char* name =
            ggml_get_name(destination);

        ggml_tensor* source =
            ggml_get_tensor(
                temporaryContext,
                name);

        ggml_backend_tensor_set(
            destination,
            ggml_get_data(source),
            0,
            ggml_nbytes(source));
    }

    model.weight0 =
    ggml_get_tensor(
        model.context,
        "model.0.conv.weight");

model.bias0 =
    ggml_get_tensor(
        model.context,
        "model.0.conv.bias");

model.weight1 =
    ggml_get_tensor(
        model.context,
        "model.1.conv.weight");

model.bias1 =
    ggml_get_tensor(
        model.context,
        "model.1.conv.bias");

    gguf_free(ggufContext);
    ggml_free(temporaryContext);

    if (model.weight0 == nullptr ||
    model.bias0 == nullptr ||
    model.weight1 == nullptr ||
    model.bias1 == nullptr)
    {
        std::cerr
            << "Layer-0 tensors were not found\n";

        return false;
    }

    return true;
}


void destroyModel(Model& model)
{
    if (model.buffer != nullptr)
    {
        ggml_backend_buffer_free(
            model.buffer);

        model.buffer = nullptr;
    }

    if (model.context != nullptr)
    {
        ggml_free(model.context);
        model.context = nullptr;
    }

    if (model.backend != nullptr)
    {
        ggml_backend_free(model.backend);
        model.backend = nullptr;
    }
}
} // namespace


int main(int argc, char** argv)
{
    const std::string modelPath =
        argc >= 2
            ? argv[1]
            : "models/yolo26n-depth-f16.gguf";

    const std::string inputPath =
    argc >= 3
        ? argv[2]
        : "experiments/ggml_layer01_test/data/"
          "layer01_input_f32.bin";

const std::string outputPath =
    argc >= 4
        ? argv[3]
        : "experiments/ggml_layer01_test/data/"
          "layer01_ggml_f32.bin";

    constexpr int inputWidth = 640;
    constexpr int inputHeight = 640;
    constexpr int inputChannels = 3;
    constexpr int outputWidth = 160;
constexpr int outputHeight = 160;
constexpr int outputChannels = 32;

    constexpr std::size_t inputElementCount =
        static_cast<std::size_t>(inputWidth) *
        inputHeight *
        inputChannels;

    constexpr std::size_t outputElementCount =
        static_cast<std::size_t>(outputWidth) *
        outputHeight *
        outputChannels;

    Model model;

    try
    {
        ggml_backend_load_all();

        if (!loadModel(modelPath, model))
        {
            destroyModel(model);
            return 1;
        }

        std::cout
            << "Backend: "
            << ggml_backend_name(model.backend)
            << '\n';

        const std::vector<float> inputData =
            readFloatFile(
                inputPath,
                inputElementCount);

        const std::size_t graphBufferSize =
            ggml_tensor_overhead() *
                GGML_DEFAULT_GRAPH_SIZE +
            ggml_graph_overhead();

        std::vector<std::uint8_t>
            graphBuffer(graphBufferSize);

        const ggml_init_params graphParameters = {
            /* .mem_size   = */ graphBufferSize,
            /* .mem_buffer = */ graphBuffer.data(),
            /* .no_alloc   = */ true,
        };

        ggml_context* graphContext =
            ggml_init(graphParameters);

        if (graphContext == nullptr)
        {
            throw std::runtime_error(
                "Could not initialize graph context");
        }

        ggml_cgraph* graph =
            ggml_new_graph(graphContext);

        ggml_tensor* input =
            ggml_new_tensor_4d(
                graphContext,
                GGML_TYPE_F32,
                inputWidth,
                inputHeight,
                inputChannels,
                1);

               ggml_set_name(
            input,
            "layer01_input");

        ggml_tensor* convolution0 =
            ggml_conv_2d(
                graphContext,
                model.weight0,
                input,
                2,
                2,
                1,
                1,
                1,
                1);

        ggml_tensor* channelBias0 =
            ggml_reshape_4d(
                graphContext,
                model.bias0,
                1,
                1,
                16,
                1);

        ggml_tensor* biased0 =
            ggml_add(
                graphContext,
                convolution0,
                ggml_repeat(
                    graphContext,
                    channelBias0,
                    convolution0));

        ggml_tensor* activated0 =
            ggml_silu(
                graphContext,
                biased0);

        ggml_tensor* convolution1 =
            ggml_conv_2d(
                graphContext,
                model.weight1,
                activated0,
                2,
                2,
                1,
                1,
                1,
                1);

        ggml_tensor* channelBias1 =
            ggml_reshape_4d(
                graphContext,
                model.bias1,
                1,
                1,
                32,
                1);

        ggml_tensor* biased1 =
            ggml_add(
                graphContext,
                convolution1,
                ggml_repeat(
                    graphContext,
                    channelBias1,
                    convolution1));

        ggml_tensor* output =
            ggml_silu(
                graphContext,
                biased1);

        ggml_set_name(
            output,
            "layer01_output");
        ggml_set_name(
            output,
            "layer0_output");

        ggml_set_output(output);

        ggml_build_forward_expand(
            graph,
            output);

        ggml_gallocr_t allocator =
            ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(
                    model.backend));

        if (allocator == nullptr)
        {
            ggml_free(graphContext);

            throw std::runtime_error(
                "Could not create graph allocator");
        }

        if (!ggml_gallocr_alloc_graph(
                allocator,
                graph))
        {
            ggml_gallocr_free(allocator);
            ggml_free(graphContext);

            throw std::runtime_error(
                "Could not allocate graph");
        }

        std::cout
            << "Input dimensions: ["
            << input->ne[0] << ", "
            << input->ne[1] << ", "
            << input->ne[2] << ", "
            << input->ne[3] << "]\n";

        std::cout
            << "Output dimensions: ["
            << output->ne[0] << ", "
            << output->ne[1] << ", "
            << output->ne[2] << ", "
            << output->ne[3] << "]\n";

        if (ggml_nelements(output) !=
            static_cast<int64_t>(
                outputElementCount))
        {
            ggml_gallocr_free(allocator);
            ggml_free(graphContext);

            throw std::runtime_error(
                "Unexpected layer-01 output size");
        }

        ggml_backend_tensor_set(
            input,
            inputData.data(),
            0,
            inputData.size() * sizeof(float));

        const ggml_status status =
            ggml_backend_graph_compute(
                model.backend,
                graph);

        if (status != GGML_STATUS_SUCCESS)
        {
            ggml_gallocr_free(allocator);
            ggml_free(graphContext);

            throw std::runtime_error(
                "GGML graph computation failed");
        }

        std::vector<float>
            outputData(outputElementCount);

        ggml_backend_tensor_get(
            output,
            outputData.data(),
            0,
            outputData.size() * sizeof(float));

        writeFloatFile(
            outputPath,
            outputData);

        float minimum = outputData.front();
        float maximum = outputData.front();

        double sum = 0.0;

        for (const float value : outputData)
        {
            minimum =
                value < minimum
                    ? value
                    : minimum;

            maximum =
                value > maximum
                    ? value
                    : maximum;

            sum += value;
        }

        std::cout
            << "Output range: "
            << minimum
            << " to "
            << maximum
            << '\n';

        std::cout
            << "Output mean: "
            << sum /
                static_cast<double>(
                    outputData.size())
            << '\n';

        std::cout
            << "Saved: "
            << outputPath
            << '\n';

        ggml_gallocr_free(allocator);
        ggml_free(graphContext);

        destroyModel(model);

        std::cout
            << "GGML layers 0-1 execution passed.\n";

        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr
            << "Error: "
            << exception.what()
            << '\n';

        destroyModel(model);

        return 1;
    }
}