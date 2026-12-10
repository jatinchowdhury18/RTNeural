#include <gmock/gmock.h>

#include <RTNeural/activation/activation.h>
#include <RTNeural/model_loader.h>
#include <cmath>
#include <limits>

using namespace testing;

TEST(ActivationTest, tanhActivationNameIsReportedCorrectly)
{
    EXPECT_THAT(RTNeural::TanhActivation<float>(1).getName(), Eq("tanh"));
}

TEST(ActivationTest, tanhActivationPassMatchesSTL)
{
    auto const input = std::vector<float> { -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f };
    auto tanh = RTNeural::TanhActivation<float>(input.size());
    auto output = std::vector<float>(input.size());
    tanh.forward(input.data(), output.data());

    auto const expected = std::vector<float> {
        std::tanh(-2.0f),
        std::tanh(-1.0f),
        std::tanh(0.0f),
        std::tanh(1.0f),
        std::tanh(2.0f),
        std::tanh(3.0f),
    };

    EXPECT_THAT(output, Pointwise(FloatNear(1e-6f), expected));
}

TEST(ActivationTest, reluActivationNameIsReportedCorrectly)
{
    EXPECT_THAT(RTNeural::ReLuActivation<float>(1).getName(), Eq("relu"));
}

TEST(ActivationTest, reluActivationPassClipsNegativeVaulesToZero)
{
    auto const input = std::vector<float> {
        -1e5f,
        -1.0f,
        std::nextafter(0.0f, -1.0f),
        0.0f,
        std::nextafter(0.0f, 1.0f),
        1.0f,
        1e5f,
    };
    auto relu = RTNeural::ReLuActivation<float>(input.size());
    auto output = std::vector<float>(input.size());
    relu.forward(input.data(), output.data());

    auto const expected = std::vector<float> {
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        std::nextafter(0.0f, 1.0f),
        1.0f,
        1e5f,
    };

    EXPECT_THAT(output, Pointwise(FloatNear(1e-6f), expected));
}

namespace
{
// 11 inputs: not a multiple of any SIMD register width, so the scalar remainder handling
// is exercised. Aligned because the xsimd backend uses aligned loads.
constexpr int leakyReluTestSize = 11;
alignas(RTNEURAL_DEFAULT_ALIGNMENT) const float leakyReluTestInput[leakyReluTestSize] {
    -1e5f, -3.0f, -1.0f, -0.5f, std::nextafter(0.0f, -1.0f), -0.0f, 0.0f, std::nextafter(0.0f, 1.0f), 0.5f, 1.0f, 1e5f
};

std::vector<float> runLeakyRelu(RTNeural::LeakyReLUActivation<float>& leakyRelu)
{
    alignas(RTNEURAL_DEFAULT_ALIGNMENT) float output[leakyReluTestSize] {};
    leakyRelu.forward(leakyReluTestInput, output);
    return { std::begin(output), std::end(output) };
}

std::vector<float> leakyReluReference(float negativeSlope)
{
    std::vector<float> expected;
    for(auto x : leakyReluTestInput)
        expected.push_back(x >= 0.0f ? x : negativeSlope * x);
    return expected;
}
}

TEST(ActivationTest, leakyReluActivationNameIsReportedCorrectly)
{
    EXPECT_THAT(RTNeural::LeakyReLUActivation<float>(1).getName(), Eq("leakyrelu"));
}

TEST(ActivationTest, leakyReluActivationDefaultSlopeMatchesPyTorch)
{
    EXPECT_THAT(RTNeural::LeakyReLUActivation<float>(1).getNegativeSlope(), FloatEq(0.01f));
}

TEST(ActivationTest, leakyReluActivationPassScalesNegativeValuesByDefaultSlope)
{
    auto leakyRelu = RTNeural::LeakyReLUActivation<float>(leakyReluTestSize);
    EXPECT_THAT(runLeakyRelu(leakyRelu), Pointwise(FloatNear(1e-6f), leakyReluReference(0.01f)));
}

TEST(ActivationTest, leakyReluActivationPassUsesSlopeFromSetter)
{
    auto leakyRelu = RTNeural::LeakyReLUActivation<float>(leakyReluTestSize);
    leakyRelu.setNegativeSlope(0.2f);
    EXPECT_THAT(leakyRelu.getNegativeSlope(), FloatEq(0.2f));
    EXPECT_THAT(runLeakyRelu(leakyRelu), Pointwise(FloatNear(1e-6f), leakyReluReference(0.2f)));
}

TEST(ActivationTest, leakyReluActivationPassSupportsSlopesGreaterThanOne)
{
    // max(x, slope * x) would only be correct for slope <= 1
    auto leakyRelu = RTNeural::LeakyReLUActivation<float>(leakyReluTestSize, 1.5f);
    EXPECT_THAT(runLeakyRelu(leakyRelu), Pointwise(FloatNear(1e-6f), leakyReluReference(1.5f)));
}

TEST(ActivationTest, leakyReluActivationPassPropagatesNanAndInfinity)
{
    constexpr auto inf = std::numeric_limits<float>::infinity();
    alignas(RTNEURAL_DEFAULT_ALIGNMENT) const float input[5] { std::numeric_limits<float>::quiet_NaN(), inf, -inf, 1.0f, -1.0f };
    alignas(RTNEURAL_DEFAULT_ALIGNMENT) float output[5] {};

    RTNeural::LeakyReLUActivation<float>(5).forward(input, output);

    EXPECT_TRUE(std::isnan(output[0]));
    EXPECT_THAT(output[1], Eq(inf));
    EXPECT_THAT(output[2], Eq(-inf));
    EXPECT_THAT(output[3], FloatEq(1.0f));
    EXPECT_THAT(output[4], FloatEq(-0.01f));
}

TEST(ActivationTest, leakyReluActivationSupportsDoublePrecision)
{
    alignas(RTNEURAL_DEFAULT_ALIGNMENT) const double input[5] { -2.0, -0.5, 0.0, 0.5, 2.0 };
    alignas(RTNEURAL_DEFAULT_ALIGNMENT) double output[5] {};

    RTNeural::LeakyReLUActivation<double>(5, 0.2).forward(input, output);

    EXPECT_THAT(std::vector<double>(std::begin(output), std::end(output)),
        Pointwise(DoubleNear(1e-12), std::vector<double> { -0.4, -0.1, 0.0, 0.5, 2.0 }));
}

namespace
{
// Adapts a std::vector to the backend-specific forward() signature of a static layer.
template <typename LayerType, typename T>
std::vector<T> runStaticLeakyRelu(LayerType& layer, const std::vector<T>& input)
{
    constexpr int size = LayerType::in_size;

#if RTNEURAL_USE_EIGEN
    Eigen::Matrix<T, size, 1> ins;
    for(int i = 0; i < size; ++i)
        ins(i) = input[(size_t)i];
    layer.forward(ins);
    return std::vector<T>(layer.outs.data(), layer.outs.data() + size);
#elif RTNEURAL_USE_XSIMD
    using v_type = xsimd::simd_type<T>;
    constexpr int v_size = (int)v_type::size;
    constexpr int v_io_size = RTNeural::ceil_div(size, v_size);

    alignas(RTNEURAL_DEFAULT_ALIGNMENT) T padded[v_io_size * v_size] {};
    std::copy(input.begin(), input.end(), padded);

    v_type ins[v_io_size];
    for(int i = 0; i < v_io_size; ++i)
        ins[i] = xsimd::load_aligned(padded + i * v_size);

    layer.forward(ins);

    for(int i = 0; i < v_io_size; ++i)
        xsimd::store_aligned(padded + i * v_size, layer.outs[i]);
    return std::vector<T>(padded, padded + size);
#else
    T ins[size];
    std::copy(input.begin(), input.end(), ins);
    layer.forward(ins);
    return std::vector<T>(std::begin(layer.outs), std::end(layer.outs));
#endif
}
}

TEST(ActivationTest, leakyReluActivationTReportsNameSizeAndType)
{
    using LayerType = RTNeural::LeakyReLUActivationT<float, 4>;
    LayerType layer;

    EXPECT_THAT(layer.getName(), Eq("leakyrelu"));
    EXPECT_TRUE(layer.isActivation());
    EXPECT_THAT((int)LayerType::in_size, Eq(4));
    EXPECT_THAT((int)LayerType::out_size, Eq(4));
}

TEST(ActivationTest, leakyReluActivationTSlopeComesFromTemplateParameters)
{
    EXPECT_THAT((RTNeural::LeakyReLUActivationT<float, 4>::getNegativeSlope()), FloatEq(0.01f));
    EXPECT_THAT((RTNeural::LeakyReLUActivationT<float, 4, 3, 10>::getNegativeSlope()), FloatEq(0.3f));
    EXPECT_THAT((RTNeural::LeakyReLUActivationT<double, 4, 1, 5>::getNegativeSlope()), DoubleEq(0.2));
    EXPECT_THAT((RTNeural::LeakyReLUActivationT<float, 4, -1, 10>::getNegativeSlope()), FloatEq(-0.1f));
}

TEST(ActivationTest, leakyReluActivationTPassMatchesReferenceForSizeThatIsNotASimdMultiple)
{
    RTNeural::LeakyReLUActivationT<float, leakyReluTestSize, 3, 10> layer;
    const std::vector<float> input(std::begin(leakyReluTestInput), std::end(leakyReluTestInput));

    EXPECT_THAT(runStaticLeakyRelu(layer, input), Pointwise(FloatNear(1e-6f), leakyReluReference(0.3f)));
}

TEST(ActivationTest, leakyReluActivationTPassSupportsSlopesGreaterThanOne)
{
    RTNeural::LeakyReLUActivationT<float, leakyReluTestSize, 3, 2> layer;
    const std::vector<float> input(std::begin(leakyReluTestInput), std::end(leakyReluTestInput));

    EXPECT_THAT(runStaticLeakyRelu(layer, input), Pointwise(FloatNear(1e-6f), leakyReluReference(1.5f)));
}

TEST(ActivationTest, leakyReluActivationTSupportsDoublePrecision)
{
    RTNeural::LeakyReLUActivationT<double, 5, 1, 5> layer;
    const std::vector<double> input { -2.0, -0.5, 0.0, 0.5, 2.0 };

    EXPECT_THAT(runStaticLeakyRelu(layer, input),
        Pointwise(DoubleNear(1e-12), std::vector<double> { -0.4, -0.1, 0.0, 0.5, 2.0 }));
}

TEST(ActivationTest, createActivationCreatesLeakyReluLayer)
{
    auto layer = RTNeural::json_parser::createActivation<float>("leakyrelu", 4);

    ASSERT_THAT(layer, NotNull());
    EXPECT_THAT(layer->getName(), Eq("leakyrelu"));
    EXPECT_THAT(layer->in_size, Eq(4));
    EXPECT_THAT(layer->out_size, Eq(4));
}

TEST(ActivationTest, createLeakyReluLoadsSlopeFromJson)
{
    const auto layerJson = nlohmann::json::parse(R"({ "negative_slope": 0.25 })");
    auto layer = RTNeural::json_parser::createLeakyReLU<float>(4, layerJson);

    EXPECT_THAT(layer->getNegativeSlope(), FloatEq(0.25f));
}

TEST(ActivationTest, createLeakyReluUsesDefaultSlopeWhenJsonHasNoSlope)
{
    auto layer = RTNeural::json_parser::createLeakyReLU<float>(4, nlohmann::json::object());

    EXPECT_THAT(layer->getNegativeSlope(), FloatEq(0.01f));
}
