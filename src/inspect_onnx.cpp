#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>


int main(int argc, char* argv[])
{
    try
    {
        if (argc < 2)
        {
            std::cerr
                << "Usage: inspect_onnx.exe <model.onnx>\n";

            return 1;
        }

        const std::wstring modelPath =
            std::filesystem::path(argv[1]).wstring();

        Ort::Env environment(
            ORT_LOGGING_LEVEL_WARNING,
            "ModelInspector");

        Ort::SessionOptions options;

        options.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_ALL);

        Ort::Session session(
            environment,
            modelPath.c_str(),
            options);

        Ort::AllocatorWithDefaultOptions allocator;

        std::cout
            << "Inputs: "
            << session.GetInputCount()
            << '\n';

        for (std::size_t index = 0;
             index < session.GetInputCount();
             ++index)
        {
            auto name =
                session.GetInputNameAllocated(
                    index,
                    allocator);

            const auto info =
                session.GetInputTypeInfo(index)
                    .GetTensorTypeAndShapeInfo();

            const std::vector<int64_t> shape =
                info.GetShape();

            std::cout
                << "Input " << index
                << " name=" << name.get()
                << " shape=[";

            for (std::size_t dimension = 0;
                 dimension < shape.size();
                 ++dimension)
            {
                std::cout << shape[dimension];

                if (dimension + 1 < shape.size())
                {
                    std::cout << ", ";
                }
            }

            std::cout << "]\n";
        }

        std::cout
            << "Outputs: "
            << session.GetOutputCount()
            << '\n';

        for (std::size_t index = 0;
             index < session.GetOutputCount();
             ++index)
        {
            auto name =
                session.GetOutputNameAllocated(
                    index,
                    allocator);

            const auto info =
                session.GetOutputTypeInfo(index)
                    .GetTensorTypeAndShapeInfo();

            const std::vector<int64_t> shape =
                info.GetShape();

            std::cout
                << "Output " << index
                << " name=" << name.get()
                << " shape=[";

            for (std::size_t dimension = 0;
                 dimension < shape.size();
                 ++dimension)
            {
                std::cout << shape[dimension];

                if (dimension + 1 < shape.size())
                {
                    std::cout << ", ";
                }
            }

            std::cout << "]\n";
        }

        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr
            << "Error: "
            << exception.what()
            << '\n';

        return 1;
    }
}