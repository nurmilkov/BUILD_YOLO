#include "ggml.h"
#include "gguf.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>


namespace
{
std::string readStringMetadata(
    const gguf_context* context,
    const char* key)
{
    const int64_t index =
        gguf_find_key(context, key);

    if (index < 0)
    {
        throw std::runtime_error(
            std::string("Missing GGUF metadata key: ") + key);
    }

    const char* value =
        gguf_get_val_str(context, index);

    if (value == nullptr)
    {
        throw std::runtime_error(
            std::string("Invalid string metadata: ") + key);
    }

    return value;
}


std::uint32_t readUint32Metadata(
    const gguf_context* context,
    const char* key)
{
    const int64_t index =
        gguf_find_key(context, key);

    if (index < 0)
    {
        throw std::runtime_error(
            std::string("Missing GGUF metadata key: ") + key);
    }

    return gguf_get_val_u32(context, index);
}


void printTensor(
    ggml_context* tensorContext,
    const char* name)
{
    ggml_tensor* tensor =
        ggml_get_tensor(tensorContext, name);

    if (tensor == nullptr)
    {
        throw std::runtime_error(
            std::string("Required tensor missing: ") + name);
    }

    std::cout
        << "[OK] "
        << name
        << "\n     type: "
        << ggml_type_name(tensor->type)
        << "\n     dimensions: [";

    const int dimensionCount =
    ggml_n_dims(tensor);

for (int dimension = 0;
     dimension < dimensionCount;
     ++dimension)
    {
        if (dimension > 0)
        {
            std::cout << ", ";
        }

        std::cout << tensor->ne[dimension];
    }

    std::cout
        << "]\n     elements: "
        << ggml_nelements(tensor)
        << "\n     bytes: "
        << ggml_nbytes(tensor)
        << "\n";
}
} // namespace


int main(int argc, char** argv)
{
    const std::string modelPath =
        argc >= 2
            ? argv[1]
            : "models/yolo26n-depth-f16.gguf";

    ggml_context* tensorContext = nullptr;

    const gguf_init_params parameters = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &tensorContext,
    };

    gguf_context* ggufContext =
        gguf_init_from_file(
            modelPath.c_str(),
            parameters);

    if (ggufContext == nullptr ||
        tensorContext == nullptr)
    {
        std::cerr
            << "Failed to load GGUF model: "
            << modelPath
            << '\n';

        if (ggufContext != nullptr)
        {
            gguf_free(ggufContext);
        }

        if (tensorContext != nullptr)
        {
            ggml_free(tensorContext);
        }

        return 1;
    }

    try
    {
        const std::string architecture =
            readStringMetadata(
                ggufContext,
                "general.architecture");

        const std::string modelName =
            readStringMetadata(
                ggufContext,
                "general.name");

        const std::string task =
            readStringMetadata(
                ggufContext,
                "yolo26_depth.task");

        const std::uint32_t inputWidth =
            readUint32Metadata(
                ggufContext,
                "yolo26_depth.input_width");

        const std::uint32_t inputHeight =
            readUint32Metadata(
                ggufContext,
                "yolo26_depth.input_height");

        const std::uint32_t outputWidth =
            readUint32Metadata(
                ggufContext,
                "yolo26_depth.output_width");

        const std::uint32_t outputHeight =
            readUint32Metadata(
                ggufContext,
                "yolo26_depth.output_height");

        const int64_t tensorCount =
            gguf_get_n_tensors(ggufContext);

        std::cout
            << "GGUF model loaded successfully\n\n"
            << "File: " << modelPath << '\n'
            << "Architecture: " << architecture << '\n'
            << "Name: " << modelName << '\n'
            << "Task: " << task << '\n'
            << "Input: "
            << inputWidth << 'x' << inputHeight << '\n'
            << "Output: "
            << outputWidth << 'x' << outputHeight << '\n'
            << "Tensor count: "
            << tensorCount << "\n\n";

        if (architecture != "yolo26-depth")
        {
            throw std::runtime_error(
                "Unexpected architecture: " +
                architecture);
        }

        if (tensorCount != 184)
        {
            throw std::runtime_error(
                "Expected 184 tensors, found " +
                std::to_string(tensorCount));
        }

        constexpr std::array<const char*, 10>
            requiredTensors = {
                "model.0.conv.weight",
                "model.0.conv.bias",
                "model.10.m.0.attn.qkv.conv.weight",
                "model.23.cal_a",
                "model.23.cal_b",
                "model.23.proj.0.conv.weight",
                "model.23.head.1.weight",
                "model.23.head.1.bias",
                "model.23.head.3.weight",
                "model.23.head.3.bias",
            };

        std::cout << "Required tensors\n";
        std::cout << "----------------\n";

        for (const char* tensorName : requiredTensors)
        {
            printTensor(
                tensorContext,
                tensorName);
        }

        std::cout
            << "\nC++ GGUF validation passed.\n";
    }
    catch (const std::exception& exception)
    {
        std::cerr
            << "\nValidation failed: "
            << exception.what()
            << '\n';

        gguf_free(ggufContext);
        ggml_free(tensorContext);

        return 1;
    }

    gguf_free(ggufContext);
    ggml_free(tensorContext);

    return 0;
}