// The goal with this file is too keep it as much C++ as possible.
// So we avoid adding Windows specific stuff if at all possible.
//
// To that end, we are also changing some fundamental use types from int/long to size_t
// where it makes sense as an actual size measurement.  We are doing this because the basic
// functions like strlen and sizeof return size_t, which varies in size from x32 to x64.
// Otherwise comparisons to strlen or assignments can report warnings of truncation.
// This also fixes all signed/unsigned mismatch warnings.
//
// Also using 'size_t' for some for loops here, because of the inherent problems of 'int'
// being signed.  I tried using 'auto', but it made poor choices that still had warnings.
// I changed all the variants that are simple and clear, and left the unusual, less clear variants as is.
// Changing to size_t fixes a large number of signed/unsigned mismatch warnings.
//
// We are also using the CRT_SECURE flags to automatically fix sprintf, sscanf into _s safe versions
// where it can. _CRT_SECURE_CPP_OVERLOAD_STANDARD_NAMES=1 _CRT_SECURE_CPP_OVERLOAD_STANDARD_NAMES_COUNT = 1
//
// All sscanf that did not use %s or %c were switched to sscanf_s to avoid warnings.

#include <map>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <vector>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <bitset>

#include "decompile_hlsl.h"

#include "structs.h"
#include "decode.h"

#include <excpt.h>

#include <cassert>
#include "log.h"
#include "version.h"

// MSVC insists we use MS's secure version of scanf, which in turn insists we
// pass the size of each string/char array as an unsigned integer. We want to
// use something like sizeof/_countof/ARRAYSIZE to make that safe even if we
// change the size of one of the buffers, but that returns a size_t, which does
// not match the type scanf is expecting to find on the stack on x64 so we need
// to cast it. That's a bit ugly, so we use this helper:
#define UCOUNTOF(...) (unsigned)_countof(__VA_ARGS__)

using namespace std;

enum DataType
{
	DT_bool,
	DT_bool4,
	DT_float,
	DT_float2,
	DT_float3,
	DT_float4,
	DT_float4x2,
	DT_float3x3,
	DT_float4x3,
	DT_float2x4,
	DT_float3x4,
	DT_float4x4,
	DT_uint4,
	DT_int4,
	DT_uint3,
	DT_int3,
	DT_uint2,
	DT_int2,
	DT_uint,
	DT_int,
	DT_float3x2, DT_float2x3, DT_float2x2,
	DT_float4x1, DT_float3x1, DT_float2x1,
	DT_float1x4, DT_float1x3, DT_float1x2, DT_float1x1,
	// FIXME: Missing types added for primitive type StructuredBuffers, but not yet rest of decompiler:
	DT_float1,
	DT_uint1, DT_int1, DT_bool1,
	DT_bool2, DT_bool3,
	DT_dword, // Same as uint (MS continues spreading the incorrect definition of a word), but has no vector or matrix variants
	DT_half4x4, DT_half4x3, DT_half4x2, DT_half4x1,
	DT_half3x4, DT_half3x3, DT_half3x2, DT_half3x1,
	DT_half2x4, DT_half2x3, DT_half2x2, DT_half2x1,
	DT_half1x4, DT_half1x3, DT_half1x2, DT_half1x1,
	DT_uint4x4, DT_uint4x3, DT_uint4x2, DT_uint4x1,
	DT_uint3x4, DT_uint3x3, DT_uint3x2, DT_uint3x1,
	DT_uint2x4, DT_uint2x3, DT_uint2x2, DT_uint2x1,
	DT_uint1x4, DT_uint1x3, DT_uint1x2, DT_uint1x1,
	DT_int4x4, DT_int4x3, DT_int4x2, DT_int4x1,
	DT_int3x4, DT_int3x3, DT_int3x2, DT_int3x1,
	DT_int2x4, DT_int2x3, DT_int2x2, DT_int2x1,
	DT_int1x4, DT_int1x3, DT_int1x2, DT_int1x1,
	DT_bool4x4, DT_bool4x3, DT_bool4x2, DT_bool4x1,
	DT_bool3x4, DT_bool3x3, DT_bool3x2, DT_bool3x1,
	DT_bool2x4, DT_bool2x3, DT_bool2x2, DT_bool2x1,
	DT_bool1x4, DT_bool1x3, DT_bool1x2, DT_bool1x1,
	DT_double, DT_double1, DT_double2, DT_double3, DT_double4,
	// FUTURE: Minimum precision types (Win8+)
	DT_Unknown
};
struct BufferEntry
{
	DataType bt;
	int matrixRow = 0;
	bool isRowMajor = false;
	string Name;
	int components = 4;
	int vectors = 1;
	bool matrix = false;
	bool integer = false;
	bool signedInteger = false;
	bool boolean = false;
	bool isDouble = false;
	int doubleElems = 0;
	// Outer to inner array strides, in constant registers.
	vector<int> strides;
};
// Key is register << 16 + offset
typedef map<int, BufferEntry> CBufferData;
typedef map<string, string> StringStringMap;

//dx9
struct ConstantValue
{
	string name;
	float x;
	float y;
	float z;
	float w;
};
//dx9

// Convenience routine to calculate just the number of swizzle components.
// Used for ibfe.  Inputs like 'o1.xy', return 2.

static string swizCount(const char *operand)
{
	const char *dot = operand ? strrchr(operand, '.') : nullptr;
	if (!dot || strchr(dot, ']'))
		return "";
	size_t count = strspn(dot + 1, "xyzw");
	return count > 1 ? to_string(count) : "";
}

class Decompiler
{
public:

	// Key is register << 16 + offset
	CBufferData mCBufferData;

	// Resources.
	map<string, int> mCBufferNames;
	map<int, string> mCBufferIdentifiers;
	string bindingAliases;

	string CBufferIdentifier(int slot) const
	{
		auto it = mCBufferIdentifiers.find(slot);
		return it == mCBufferIdentifiers.end() ? "cb" + to_string(slot) : it->second;
	}

	map<int, string> mSamplerNames;
	map<int, int>    mSamplerNamesArraySize;
	map<int, string> mSamplerComparisonNames;
	map<int, int>    mSamplerComparisonNamesArraySize;

	map<int, string> mTextureNames;
	map<int, int>    mTextureNamesArraySize;
	map<int, string> mTextureType;

	map<int, string> mUAVNames;
	map<int, int>    mUAVNamesArraySize;
	map<int, string> mUAVType;
	map<int, string> mGroupSharedTypes;
	set<uint32_t> mAtomicUAVs;
	set<uint32_t> mSignedAtomicUAVs;
	set<uint32_t> mSignedAtomicTGSM;
	map<uint32_t, set<uint32_t>> mSignedAtomicWordOffsets;
	map<uint32_t, set<uint32_t>> mUnsignedAtomicWordOffsets;
	set<uint32_t> mPerFieldWordUAVs;
	map<uint32_t, set<uint32_t>> mSignedAtomicTGSMWordOffsets;
	map<uint32_t, set<uint32_t>> mUnsignedAtomicTGSMWordOffsets;
	set<uint32_t> mPerFieldWordTGSM;
	map<const Instruction*, uint32_t> mResolvedAtomicByteOff;
	bool mInHullPatchFunc = false;
	bool mHullHasCtrlPhase = false;
	bool mHullPhaseInstanced = false;
	string mHullPatchFuncHeader;
	string mHullPatchFuncFooter;
	bool mHasSubroutines = false;
	bool mInSubroutine = false;
	bool mHasInterfaces = false;
	bool mInFuncBody = false;
	bool mMainClosed = false;
	uint32_t mCurrentFbId = 0;
	map<uint32_t, string> mFuncBodyCode;
	map<uint32_t, int> mFuncBodyMaxThisCb;
	size_t mSubroutineDeclBackOffset = 0;
	set<pair<ResourceGroup, uint32_t>> mWordBuffers;
	string mRuntimeInput;

	// SM5.1 operands are keyed by range ID, with a separate absolute descriptor index.
	// Keep that ID through translation and restore the physical binding at declaration time.
	bool model51 = false;
	struct DescriptorRange
	{
		uint32_t first, last, space;
		bool array() const { return first != last; }
	};
	map<string, DescriptorRange> ranges;

	static string RangeIndex(string index, uint32_t first, bool nonUniform)
	{
		size_t add = index.find('+');
		string relative;
		if (!isdigit((unsigned char)index[0]))
		{
			relative = "asint(" + index.substr(0, add) + ")";
			index = add == string::npos ? "0" : index.substr(add + 1);
		}
		long long offset = stoll(index) - first;
		if (relative.empty()) relative = to_string(offset);
		else if (offset) relative += (offset < 0 ? " - " : " + ") + to_string(abs(offset));
		return nonUniform ? "NonUniformResourceIndex(" + relative + ")" : relative;
	}

	void ReadDescriptor(string &token, const string &line, size_t &pos)
	{
		size_t begin = token.find_first_not_of("-|");
		if (begin == string::npos || !strchr("CTUS", token[begin])) return;
		bool cb = token.compare(begin, 2, "CB") == 0;
		size_t digit = begin + (cb ? 2 : 1);
		if (digit >= token.size() || !isdigit((unsigned char)token[digit])) return;
		size_t open = token.find('[', digit);
		size_t close = token.find(']', open);
		if (open == string::npos || close == string::npos) return;
		string index = token.substr(open + 1, close - open - 1);
		char kind = cb ? 'b' : (char)tolower(token[begin]);
		int slot = atoi(token.c_str() + digit);
		string key = kind + to_string(slot);
		bool nonUniform = line.compare(pos, 15, " { nonuniform }") == 0;
		if (nonUniform)
		{
			pos += 15;
			if (pos < line.size() && line[pos] == ',') ++pos;
		}
		size_t colon = index.find(':');
		if (colon != string::npos)
		{
			size_t space = line.find("space=");
			string upper = index.substr(colon + 1);
			ranges[key] = { (uint32_t)stoul(index), upper == "unbounded" || upper == "*" ? UINT32_MAX : (uint32_t)stoul(upper),
				space == string::npos ? 0u : (uint32_t)stoul(line.substr(space + 6)) };
		}
		else if (!ranges.count(key))
			throw runtime_error("Missing SM5.1 range for " + key);
		else if (ranges.at(key).array())
		{
			string address = RangeIndex(index, ranges.at(key).first, nonUniform);
			if (cb)
			{
				token.replace(begin, close + 1 - begin, "cb" + to_string(slot) + "[" + address + "]");
				return;
			}
			auto &names = kind == 't' ? mTextureNames : kind == 'u' ? mUAVNames :
				mSamplerComparisonNames.count(slot) ? mSamplerComparisonNames : mSamplerNames;
			if (!names.count(slot)) throw runtime_error("Missing name for SM5.1 binding " + key);
			string &name = names.at(slot);
			name = name.substr(0, name.find('[')) + "[" + address + "]";
		}
		token.replace(begin, close + 1 - begin, cb ? "cb" + to_string(slot) : key);
	}

	void RestoreBindings(string &output) const
	{
		size_t limit = output.find("void main(");
		if (limit == string::npos) limit = output.size();
		size_t first = output.find(" : register(");
		if (first == string::npos || first >= limit) return;

		string out;
		out.reserve(output.size() + 256);
		size_t cursor = 0;
		size_t pos = first;
		while (pos != string::npos && pos < limit)
		{
			size_t end = output.find(')', pos);
			if (end == string::npos || end >= limit) break;
			string key = output.substr(pos + 12, end - pos - 12);
			if (!ranges.count(key)) throw runtime_error("Undeclared SM5.1 binding " + key);
			const auto &range = ranges.at(key);
			string binding = key[0] + to_string(range.first);
			if (range.space) binding += ", space" + to_string(range.space);
			if (range.array())
			{
				string count = range.last == UINT32_MAX ? "" : to_string(range.last - range.first + 1);
				out.append(output, cursor, pos - cursor);
				out += "[";
				out += count;
				out += "] : register(";
				out += binding;
				cursor = end;
			}
			else
			{
				out.append(output, cursor, (pos + 12) - cursor);
				out += binding;
				cursor = end;
			}
			pos = output.find(" : register(", end);
		}
		out.append(output, cursor, output.size() - cursor);
		output.swap(out);
	}

	map<string, string> mStructuredBufferTypes;
	set<string> mStructuredBufferUsedNames;

	//dx9
	map<int, string> mUniformNames;
	map<int, string> mBoolUniformNames;
	map<int, ConstantValue> mConstantValues;
	map<int, string> mInputNames;
	//dx9

	// Output register tracking.
	map<string, string> mOutputRegisterValues;
	map<string, DataType> mOutputRegisterType;
	string mShaderType;
	string mSV_Position;
	bool mUsesProjection;
	Instruction *mLastStatement;
	string mMulOperand, mMulOperand2, mMulTarget;
	StringStringMap mRemappedOutputRegisters;
	vector<pair<string, string> > mRemappedInputRegisters;
	set<string> mBooleanRegisters;

	DecompilerSettings *G;

	vector<char> mOutput;
	size_t mCodeStartPos;		// Used as index into buffer, name misleadingly suggests pointer usage.
	bool mErrorOccurred;
	bool mPatched;
	int uuidVar;

	// Auto-indent of generated code
	const char* indent = "  ";
	int nestCount;

	Decompiler()
		: mLastStatement(0),
		uuidVar(0),
		nestCount(0)
	{}

	void logDecompileError(const string &err)
	{
		mErrorOccurred = true;
		LogInfo("    error parsing shader> %s\n", err.c_str());
	}

	DataType TranslateType(const char *name)
	{
		if (!strcmp(name, "float4x4")) return DT_float4x4;
		if (!strcmp(name, "float4x3")) return DT_float4x3;
		if (!strcmp(name, "float4x2")) return DT_float4x2;
		if (!strcmp(name, "float2x4")) return DT_float2x4;
		if (!strcmp(name, "float3x4")) return DT_float3x4;
		if (!strcmp(name, "float4")) return DT_float4;
		if (!strcmp(name, "float3x3")) return DT_float3x3;
		if (!strcmp(name, "float3")) return DT_float3;
		if (!strcmp(name, "float2")) return DT_float2;
		if (!strcmp(name, "float1")) return DT_float;
		if (!strcmp(name, "float")) return DT_float;
		if (!strcmp(name, "bool")) return DT_bool;
		if (!strcmp(name, "bool4")) return DT_bool4;
		if (!strcmp(name, "uint4")) return DT_uint4;
		if (!strcmp(name, "uint3")) return DT_uint3;
		if (!strcmp(name, "uint2")) return DT_uint2;
		if (!strcmp(name, "uint")) return DT_uint;
		if (!strcmp(name, "int4")) return DT_int4;
		if (!strcmp(name, "int3")) return DT_int3;
		if (!strcmp(name, "int2")) return DT_int2;
		if (!strcmp(name, "int")) return DT_int;
		// FIXME: Missing types added for primitive type StructuredBuffers, but not yet rest of decompiler:
#define DT(x) do { if (!strcmp(name, #x)) return DT_##x; } while (0)
		DT(float3x2); DT(float2x3); DT(float2x2);
		DT(float4x1); DT(float3x1); DT(float2x1);
		DT(float1x4); DT(float1x3); DT(float1x2); DT(float1x1);
		DT(float1); DT(uint1); DT(int1); DT(bool1);
		DT(bool2); DT(bool3);
		DT(dword);
		DT(half4x4); DT(half4x3); DT(half4x2); DT(half4x1);
		DT(half3x4); DT(half3x3); DT(half3x2); DT(half3x1);
		DT(half2x4); DT(half2x3); DT(half2x2); DT(half2x1);
		DT(half1x4); DT(half1x3); DT(half1x2); DT(half1x1);
		DT(uint4x4); DT(uint4x3); DT(uint4x2); DT(uint4x1);
		DT(uint3x4); DT(uint3x3); DT(uint3x2); DT(uint3x1);
		DT(uint2x4); DT(uint2x3); DT(uint2x2); DT(uint2x1);
		DT(uint1x4); DT(uint1x3); DT(uint1x2); DT(uint1x1);
		DT(int4x4); DT(int4x3); DT(int4x2); DT(int4x1);
		DT(int3x4); DT(int3x3); DT(int3x2); DT(int3x1);
		DT(int2x4); DT(int2x3); DT(int2x2); DT(int2x1);
		DT(int1x4); DT(int1x3); DT(int1x2); DT(int1x1);
		DT(bool4x4); DT(bool4x3); DT(bool4x2); DT(bool4x1);
		DT(bool3x4); DT(bool3x3); DT(bool3x2); DT(bool3x1);
		DT(bool2x4); DT(bool2x3); DT(bool2x2); DT(bool2x1);
		DT(bool1x4); DT(bool1x3); DT(bool1x2); DT(bool1x1);
		DT(double); DT(double1); DT(double2); DT(double3); DT(double4);
#undef DT
		logDecompileError("Unknown data type: " + string(name));
		return DT_Unknown;
	}

	// Make this bump to new line slightly more clear by making it a convenience routine.
	static void NextLine(const char *c, size_t &pos, size_t max)
	{
		while (pos < max && c[pos] != 0x0a) pos++;
		if (pos < max) pos++;
	}

	// Just take the current input line, and copy it to the output.
	// This is used when we aren't sure what to do with something, and gives us the lines
	// in the output as ASM for reference. Specifically modifying the input pos.
	void ASMLineOut(const char *c, size_t &pos, size_t max)
	{
		const char *end = find(c + pos, c + max, '\n');
		appendOutput((string(c + pos, end) + "\n").c_str());
	}


	// This is to fix a specific problem seen with Batman, where the fxc compiler
	// is aggressive and packs the input down to a single float4, where it should
	// be two float2's. This is going to fix only this specific case, because there
	// are other times when the packing is right.
	// We'll do this by reading ahead a full line, and seeing if the upcoming
	// sequence is of the form:
	// Name                 Index   Mask Register SysValue  Format   Used
	// -------------------- ----- ------ -------- -------- ------- ------
	// TEXCOORD                 0   xy          0     NONE   float   xy  
	// TEXCOORD                 1   xy          1     NONE   float   xy  
	//
	// The goal is to switch from outputing:
	//		float2 v0 : TEXCOORD0,
	//		float2 v1 : TEXCOORD1,
	// to:
	//		float4 v0 : TEXCOORD0,	// change packing to float4 if different texcoord
	//		float2 v1 : TEXCOORD1,
	//
	// This is only going to be done for TEXCOORD.  I've looked at examples of 
	// outputs like SV_TARGET, where fxc could have packed them, but it did not.
	// Adding the extra parts there creates spurious warnings, so for now, 
	// we'll only do TEXCOORD as a known problem.
	// This does also unfortunately create warnings for the TEXCOORD outputs, but
	// I was unable to find any other way to avoid the fxc packing optimization.

	bool SkipPacking(const char *c, map<string, DataType> inUse)
	{
		char name[256], mask[16], sysvalue[16], format[16];
		int index, reg1, reg2; format[0] = 0; mask[0] = 0;
		size_t pos = 0;

		int numRead = sscanf_s(c + pos, "// %s %d %s %d %s %s",
			name, UCOUNTOF(name), &index, mask, UCOUNTOF(mask), &reg1, sysvalue, UCOUNTOF(sysvalue), format, UCOUNTOF(format));
		if (numRead != 6)
			return false;
		name[sizeof(name) - 1] = '\0'; // Appease the static analysis gods
		if (strcmp(name, "TEXCOORD") != 0)
			return false;

		// Any v* register already active needs to be skipped, to allow the 
		// normal packing to succeed.  input:v1.xy + w1.zw. or output:o1.xy + p1.zw
		if (inUse.find(string("v" + to_string(reg1))) != inUse.end())
			return false;
		if (inUse.find(string("o" + to_string(reg1))) != inUse.end())
			return false;

		// skip pointer in order to parse next line
		while (c[pos] != 0x0a && pos < 200) pos++; pos++;

		numRead = sscanf_s(c + pos, "// %s %d %s %d %s %s",
			name, UCOUNTOF(name), &index, mask, UCOUNTOF(mask), &reg2, sysvalue, UCOUNTOF(sysvalue), format, UCOUNTOF(format));
		if (numRead != 6)
			return false;
		name[sizeof(name) - 1] = '\0'; // Appease the static analysis gods
		if (strcmp(name, "TEXCOORD") != 0)
			return false;

		string line1, line2;
		if (gLogDebug)
		{
			line1 = string(c + 0);
			line1 = line1.substr(0, line1.find('\n'));
			line2 = string(c + pos);
			line2 = line2.substr(0, line2.find('\n'));
		}

		// The key aspect is whether we are supposed to use a different Register.
		if (reg1 == reg2)
		{
			LogDebug("    SkipPacking false for v%d==v%d\n", reg1, reg2);
			LogDebug("      %s\n", line1.c_str());
			LogDebug("      %s\n", line2.c_str());
			return false;
		}

		LogDebug("    SkipPacking true for:\n");
		LogDebug("      %s\n", line1.c_str());
		LogDebug("      %s\n", line2.c_str());

		return true;
	}

	// Looking up the interpolation values for a given input, like 'centroid'
	// or 'linear centroid'.  These are not found in the text declaration for
	// Input Signature, so we are fetching them from the already parsed James-
	// Jones input.  Otherwise we'd need to parse the dcl_input_ps phrases.

	string GetInterpolation(Shader *shader, string vRegister)
	{
		string interpolation = "";

		for (const Declaration &declaration : shader->asPhase[MAIN_PHASE].ppsDecl[0])
		{
			if (declaration.eOpcode == OPCODE_DCL_INPUT_PS || declaration.eOpcode == OPCODE_DCL_INPUT_PS_SIV)
			{
				int regOut = stoi(vRegister.substr(1));
				uint32_t binReg = declaration.asOperands[0].ui32RegisterNumber;
				if (regOut == binReg)
				{
					switch (declaration.value.eInterpolation)
					{
					case INTERPOLATION_CONSTANT:
						// The constant interpolation modifier in assembly means do not
						// interpolate, which in HLSL uses the nointerpolation modifier.
						// Seen in Arkham Knight
						interpolation = "nointerpolation ";
						break;
					// Let's skip adding this, as it's the default, and adds noise.
					//case INTERPOLATION_LINEAR:
					//	interpolation = "linear ";
					//	break;
					case INTERPOLATION_LINEAR_CENTROID:
						interpolation = "linear centroid ";
						break;
					case INTERPOLATION_LINEAR_NOPERSPECTIVE:
						interpolation = "linear noperspective ";
						break;
					case INTERPOLATION_LINEAR_NOPERSPECTIVE_CENTROID:
						interpolation = "linear noperspective centroid ";
						break;
					case INTERPOLATION_LINEAR_SAMPLE:
						interpolation = "linear sample ";
						break;
					case INTERPOLATION_LINEAR_NOPERSPECTIVE_SAMPLE:
						interpolation = "linear noperspective sample ";
						break;

					default:
						break;
					}
				}
			}
		}

		return interpolation;
	}


	string mOutputAssignments;
	map<uint32_t, string> mStreamOutputAssignments;
	bool mMultiStreamGS = false;
	bool mIntegerICB = false;
	set<uint32_t> mIntegerIndexableTemps;
	set<uint32_t> mIntegerOutputs;
	bool multiThreadGroup = false;

	// A one-element array starts a fresh signature register without changing interpolation.
	// Keep genuinely packed fields as separate semantics in the same register.
	static set<uint32_t> SeparateFields(const InOutSignature *sig, uint32_t count)
	{
		set<uint32_t> separate;
		map<uint32_t, uint32_t> masks;
		for (uint32_t i = 0; i < count; ++i) masks[sig[i].ui32Register] |= sig[i].ui32Mask;
		for (uint32_t i = 0; i < count; ++i)
		{
			const auto &a = sig[i];
			if (a.ui32Mask == 15 || !(a.ui32Mask & 1) || a.eSystemValueType != NAME_UNDEFINED) continue;
			for (uint32_t j = 0; j < i; ++j)
			{
				const auto &b = sig[j];
				if (b.ui32Register == a.ui32Register || a.eComponentType != b.eComponentType || b.eSystemValueType != NAME_UNDEFINED) continue;
				if (bitset<4>(a.ui32Mask).count() + bitset<4>(masks[b.ui32Register]).count() <= 4)
				{
					separate.insert(i);
					break;
				}
			}
		}
		return separate;
	}

	static set<uint32_t> SeparatePatchConstants(const vector<InOutSignature> &userPatches, const InOutSignature *allSig, uint32_t allCount)
	{
		set<uint32_t> sepPC = userPatches.empty() ? set<uint32_t>() : SeparateFields(userPatches.data(), static_cast<uint32_t>(userPatches.size()));
		for (uint32_t i = 0; i < userPatches.size(); ++i)
		{
			const auto &p = userPatches[i];
			if (p.ui32Mask == 15 || !(p.ui32Mask & 1)) continue;
			bool sharesReg = false;
			for (uint32_t k = 0; k < allCount; ++k)
			{
				const auto &other = allSig[k];
				if (other.ui32Register == p.ui32Register &&
					(string(other.SemanticName) != string(p.SemanticName) ||
						other.ui32SemanticIndex != p.ui32SemanticIndex ||
						other.ui32Mask != p.ui32Mask))
				{
					sharesReg = true;
					break;
				}
			}
			if (!sharesReg) sepPC.insert(i);
		}
		return sepPC;
	}

	void WriteGeometrySignature(Shader *shader)
	{
		mIntegerOutputs.clear();
		const ShaderInfo &info = *shader->sInfo;
		string primitive, args, attributes, locals;
		int vertices = 0;
		map<uint32_t, string> streamTopologies;
		uint32_t currentStream = 0;
		mStreamOutputAssignments.clear();
		mMultiStreamGS = false;
		for (const Declaration &decl : shader->asPhase[MAIN_PHASE].ppsDecl[0])
		{
			if (decl.eOpcode == OPCODE_DCL_GS_INPUT_PRIMITIVE)
			{
				switch (decl.value.eInputPrimitive)
				{
					case PRIMITIVE_POINT: primitive = "point"; vertices = 1; break;
					case PRIMITIVE_LINE: primitive = "line"; vertices = 2; break;
					case PRIMITIVE_TRIANGLE: primitive = "triangle"; vertices = 3; break;
					case PRIMITIVE_LINE_ADJ: primitive = "lineadj"; vertices = 4; break;
					case PRIMITIVE_TRIANGLE_ADJ: primitive = "triangleadj"; vertices = 6; break;
				}
			}
			if (decl.eOpcode == OPCODE_DCL_STREAM)
				currentStream = decl.asOperands[0].ui32RegisterNumber;
			if (decl.eOpcode == OPCODE_DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY)
			{
				string topo;
				switch (decl.value.eOutputPrimitiveTopology)
				{
					case PRIMITIVE_TOPOLOGY_POINTLIST: topo = "PointStream"; break;
					case PRIMITIVE_TOPOLOGY_LINESTRIP: topo = "LineStream"; break;
					case PRIMITIVE_TOPOLOGY_TRIANGLESTRIP: topo = "TriangleStream"; break;
				}
				if (!topo.empty()) streamTopologies[currentStream] = topo;
			}
			if (decl.eOpcode == OPCODE_DCL_MAX_OUTPUT_VERTEX_COUNT)
				attributes += "[maxvertexcount(" + to_string(decl.value.ui32MaxOutputVertexCount) + ")]\n";
			if (decl.eOpcode == OPCODE_DCL_GS_INSTANCE_COUNT)
				attributes += "[instance(" + to_string(decl.value.ui32GSInstanceCount) + ")]\n";
			if (decl.eOpcode == OPCODE_DCL_INPUT)
			{
				const auto type = decl.asOperands[0].eType;
				if (type == OPERAND_TYPE_INPUT_PRIMITIVEID || type == OPERAND_TYPE_INPUT_GS_INSTANCE_ID)
				{
					string name = type == OPERAND_TYPE_INPUT_PRIMITIVEID ? "vPrim" : "vGSInstanceID";
					string semantic = type == OPERAND_TYPE_INPUT_PRIMITIVEID ? "SV_PrimitiveID" : "SV_GSInstanceID";
					args += "  uint " + name + " : " + semantic + ",\n";
					nativeUintInputs.insert(name);
				}
			}
		}
		if (!vertices || streamTopologies.empty() || !info.ui32NumOutputSignatures)
			throw runtime_error("Unsupported geometry shader topology");

		string declarations, vertexInputs;
		uint32_t slots = 0;
		if (info.ui32NumInputSignatures)
		{
			const uint32_t count = info.ui32NumInputSignatures;
			const auto *sig = info.psInputSignatures;
			const auto separate = SeparateFields(sig, count);
			declarations += "\nstruct GSInput {\n";
			for (uint32_t i = 0; i < count; ++i)
			{
				const auto &param = sig[i];
				// The primitive ID has its own declaration and no per-vertex register.
				if (param.ui32Register == UINT32_MAX && param.eSystemValueType == NAME_PRIMITIVE_ID)
					continue;
				if (param.ui32Register >= 32)
					throw runtime_error("Unsupported geometry shader register");
				string mask;
				for (int lane = 0; lane < 4; ++lane)
					if (param.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
				string type = param.eComponentType == INOUT_COMPONENT_UINT32 ? "uint" : param.eComponentType == INOUT_COMPONENT_SINT32 ? "int" : "float";
				string field = "value" + to_string(i);
				string slot = to_string(param.ui32Register);
				declarations += "  " + type + (mask.size() > 1 ? to_string(mask.size()) : "") + " " + field + (separate.count(i) ? "[1] : " : " : ") + param.SemanticName + to_string(param.ui32SemanticIndex) + ";\n";
				if (separate.count(i)) field += "[0]";
				slots = max(slots, param.ui32Register + 1);
				string value = "vertices[i]." + field;
				if (type != "float") value = "asfloatbits(" + value + ")";
				vertexInputs += "    v[i][" + slot + "]." + mask + " = " + value + ";\n";
			}
			declarations += "};\n";
		}

		map<uint32_t, vector<InOutSignature>> byStream;
		for (uint32_t i = 0; i < info.ui32NumOutputSignatures; ++i)
			byStream[info.psOutputSignatures[i].ui32Stream].push_back(info.psOutputSignatures[i]);
		mMultiStreamGS = byStream.size() > 1 || (byStream.size() == 1 && byStream.begin()->first != 0);

		set<uint32_t> declaredOutputs;
		for (const auto &entry : byStream)
			for (const auto &param : entry.second)
				if (param.ui32Register < 32 && param.eComponentType != INOUT_COMPONENT_FLOAT32)
					mIntegerOutputs.insert(param.ui32Register);
		string streamParams, vertexLocals;
		for (const auto &entry : byStream)
		{
			const uint32_t s = entry.first;
			const auto &list = entry.second;
			const string structName = mMultiStreamGS ? ("GSOutput" + to_string(s)) : "GSOutput";
			const string varName = mMultiStreamGS ? ("vertex" + to_string(s)) : "vertex";
			const string streamName = "m" + to_string(s);
			const string topo = streamTopologies.count(s) ? streamTopologies.at(s) : streamTopologies.begin()->second;
			const auto separate = SeparateFields(list.data(), static_cast<uint32_t>(list.size()));
			declarations += "\nstruct " + structName + " {\n";
			string assignments;
			for (uint32_t i = 0; i < list.size(); ++i)
			{
				const auto &param = list[i];
				if (param.ui32Register >= 32)
					throw runtime_error("Unsupported geometry shader register");
				string mask;
				for (int lane = 0; lane < 4; ++lane)
					if (param.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
				string type = param.eComponentType == INOUT_COMPONENT_UINT32 ? "uint" : param.eComponentType == INOUT_COMPONENT_SINT32 ? "int" : "float";
				string field = "value" + to_string(i);
				string slot = to_string(param.ui32Register);
				declarations += "  " + type + (mask.size() > 1 ? to_string(mask.size()) : "") + " " + field + (separate.count(i) ? "[1] : " : " : ") + param.SemanticName + to_string(param.ui32SemanticIndex) + ";\n";
				if (separate.count(i)) field += "[0]";
				const bool isIntReg = mIntegerOutputs.count(param.ui32Register) != 0;
				if (declaredOutputs.insert(param.ui32Register).second)
					locals += string(isIntReg ? "  uint4 o" : "  float4 o") + slot + " = 0;\n";
				string value = "o" + slot + "." + mask;
				if (isIntReg && type == "float") value = "asfloat(" + value + ")";
				else if (type != "float") value = "as" + type + "(" + value + ")";
				assignments += "  " + varName + "." + field + " = " + value + ";\n";
			}
			declarations += "};\n";
			mStreamOutputAssignments[s] = assignments;
			if (s == 0) mOutputAssignments = assignments;
			if (!streamParams.empty()) streamParams += ",\n";
			streamParams += "  inout " + topo + "<" + structName + "> " + streamName;
			vertexLocals += "  " + structName + " " + varName + ";\n";
		}
		if (slots)
		{
			string count = to_string(vertices);
			args = "  " + primitive + " GSInput vertices[" + count + "],\n" + args;
			locals += "  float4 v[" + count + "][" + to_string(slots) + "];\n";
			locals += "  [unroll] for (int i = 0; i < " + count + "; ++i) {\n" + vertexInputs + "  }\n";
		}
		string signature = declarations + "\n" + attributes + "void main(\n" + args + streamParams + ")\n{\n" + vertexLocals + locals;
		mOutput.insert(mOutput.end(), signature.begin(), signature.end());
	}

	void WriteDomainSignature(Shader *shader)
	{
		mIntegerOutputs.clear();
		const ShaderInfo &info = *shader->sInfo;
		uint32_t inCP = 0;
		string domain = "tri";
		int domainWidth = 3;
		for (const Declaration &decl : shader->asPhase[MAIN_PHASE].ppsDecl[0])
		{
			if (decl.eOpcode == OPCODE_DCL_INPUT_CONTROL_POINT_COUNT)
				inCP = decl.value.ui32MaxOutputVertexCount;
			else if (decl.eOpcode == OPCODE_DCL_TESS_DOMAIN)
			{
				if (decl.value.eTessDomain == TESSELLATOR_DOMAIN_QUAD) { domain = "quad"; domainWidth = 2; }
				else if (decl.value.eTessDomain == TESSELLATOR_DOMAIN_ISOLINE) { domain = "isoline"; domainWidth = 2; }
				else { domain = "tri"; domainWidth = 3; }
			}
		}

		string declarations, args, locals;
		// Patch constants (PCSG).
		if (info.ui32NumPatchConstantSignatures)
		{
			vector<InOutSignature> tessFactors, insideFactors, userPatches;
			for (uint32_t i = 0; i < info.ui32NumPatchConstantSignatures; ++i)
			{
				const auto &p = info.psPatchConstantSignatures[i];
				if (p.SemanticName == "SV_TessFactor") tessFactors.push_back(p);
				else if (p.SemanticName == "SV_InsideTessFactor") insideFactors.push_back(p);
				else userPatches.push_back(p);
			}
			auto bySemIdx = [](const InOutSignature &a, const InOutSignature &b) { return a.ui32SemanticIndex < b.ui32SemanticIndex; };
			sort(tessFactors.begin(), tessFactors.end(), bySemIdx);
			sort(insideFactors.begin(), insideFactors.end(), bySemIdx);

			declarations += "\nstruct DSPatch {\n";
			set<uint32_t> declaredPC;
			string pcUnpack;
			auto ensurePC = [&](uint32_t reg) {
				if (declaredPC.insert(reg).second)
					locals += "  float4 vpc" + to_string(reg) + " = 0;\n";
			};
			if (!tessFactors.empty())
			{
				declarations += "  float edges[" + to_string(tessFactors.size()) + "] : SV_TessFactor;\n";
				for (size_t i = 0; i < tessFactors.size(); ++i)
				{
					const auto &p = tessFactors[i];
					if (!p.ui32ReadWriteMask) continue;
					ensurePC(p.ui32Register);
					string mask;
					for (int lane = 0; lane < 4; ++lane)
						if (p.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
					pcUnpack += "  vpc" + to_string(p.ui32Register) + "." + mask + " = patch.edges[" + to_string(i) + "];\n";
				}
			}
			if (!insideFactors.empty())
			{
				if (insideFactors.size() == 1)
					declarations += "  float inside : SV_InsideTessFactor;\n";
				else
					declarations += "  float inside[" + to_string(insideFactors.size()) + "] : SV_InsideTessFactor;\n";
				for (size_t i = 0; i < insideFactors.size(); ++i)
				{
					const auto &p = insideFactors[i];
					if (!p.ui32ReadWriteMask) continue;
					ensurePC(p.ui32Register);
					string mask;
					for (int lane = 0; lane < 4; ++lane)
						if (p.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
					string src = insideFactors.size() == 1 ? "patch.inside" : ("patch.inside[" + to_string(i) + "]");
					pcUnpack += "  vpc" + to_string(p.ui32Register) + "." + mask + " = " + src + ";\n";
				}
			}
			const auto sepPC = SeparatePatchConstants(userPatches, info.psPatchConstantSignatures, info.ui32NumPatchConstantSignatures);
			for (uint32_t i = 0; i < userPatches.size(); ++i)
			{
				const auto &p = userPatches[i];
				string mask;
				for (int lane = 0; lane < 4; ++lane)
					if (p.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
				string type = p.eComponentType == INOUT_COMPONENT_UINT32 ? "uint" : p.eComponentType == INOUT_COMPONENT_SINT32 ? "int" : "float";
				string field = "patchVal" + to_string(i);
				declarations += "  " + type + (mask.size() > 1 ? to_string(mask.size()) : "") + " " + field + (sepPC.count(i) ? "[1] : " : " : ") + p.SemanticName + to_string(p.ui32SemanticIndex) + ";\n";
				if (sepPC.count(i)) field += "[0]";
				if (p.ui32ReadWriteMask)
				{
					ensurePC(p.ui32Register);
					string val = "patch." + field;
					if (type != "float") val = "asfloatbits(" + val + ")";
					pcUnpack += "  vpc" + to_string(p.ui32Register) + "." + mask + " = " + val + ";\n";
				}
			}
			declarations += "};\n";
			args += "  DSPatch patch,\n";
			locals += pcUnpack;
		}

		args += "  float" + to_string(domainWidth) + " vDomain : SV_DomainLocation,\n";

		// Control point inputs (ISGN).
		if (info.ui32NumInputSignatures && inCP > 0)
		{
			const uint32_t count = info.ui32NumInputSignatures;
			const auto *sig = info.psInputSignatures;
			const auto sep = SeparateFields(sig, count);
			uint32_t slots = 0;
			string cpUnpack;
			declarations += "\nstruct DSInput {\n";
			for (uint32_t i = 0; i < count; ++i)
			{
				const auto &p = sig[i];
				if (p.ui32Register >= 32) continue;
				string mask;
				for (int lane = 0; lane < 4; ++lane)
					if (p.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
				string type = p.eComponentType == INOUT_COMPONENT_UINT32 ? "uint" : p.eComponentType == INOUT_COMPONENT_SINT32 ? "int" : "float";
				string field = "value" + to_string(i);
				declarations += "  " + type + (mask.size() > 1 ? to_string(mask.size()) : "") + " " + field + (sep.count(i) ? "[1] : " : " : ") + p.SemanticName + to_string(p.ui32SemanticIndex) + ";\n";
				if (sep.count(i)) field += "[0]";
				slots = max(slots, p.ui32Register + 1);
				string val = "controlPoints[i]." + field;
				if (type != "float") val = "asfloatbits(" + val + ")";
				cpUnpack += "    vicp[i][" + to_string(p.ui32Register) + "]." + mask + " = " + val + ";\n";
			}
			declarations += "};\n";
			if (slots)
			{
				args += "  const OutputPatch<DSInput, " + to_string(inCP) + "> controlPoints,\n";
				locals += "  float4 vicp[" + to_string(inCP) + "][" + to_string(slots) + "];\n";
				locals += "  [unroll] for (int i = 0; i < " + to_string(inCP) + "; ++i) {\n" + cpUnpack + "  }\n";
			}
		}

		// Domain shader outputs (OSGN).
		for (uint32_t i = 0; i < info.ui32NumOutputSignatures; ++i)
		{
			const auto &p = info.psOutputSignatures[i];
			if (p.ui32Register < 32 && p.eComponentType != INOUT_COMPONENT_FLOAT32)
				mIntegerOutputs.insert(p.ui32Register);
		}
		set<uint32_t> declaredOutputs;
		for (uint32_t i = 0; i < info.ui32NumOutputSignatures; ++i)
		{
			const auto &p = info.psOutputSignatures[i];
			if (p.ui32Register >= 32) continue;
			string mask;
			for (int lane = 0; lane < 4; ++lane)
				if (p.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
			string type = p.eComponentType == INOUT_COMPONENT_UINT32 ? "uint" : p.eComponentType == INOUT_COMPONENT_SINT32 ? "int" : "float";
			string var = "out_" + to_string(i);
			string slot = to_string(p.ui32Register);
			const bool isIntReg = mIntegerOutputs.count(p.ui32Register) != 0;
			args += "  out " + type + (mask.size() > 1 ? to_string(mask.size()) : "") + " " + var + " : " + p.SemanticName + to_string(p.ui32SemanticIndex) + ",\n";
			if (declaredOutputs.insert(p.ui32Register).second) locals += string(isIntReg ? "  uint4 o" : "  float4 o") + slot + " = 0;\n";
			string val = "o" + slot + "." + mask;
			if (isIntReg && type == "float") val = "asfloat(" + val + ")";
			else if (type != "float") val = "as" + type + "(" + val + ")";
			mOutputAssignments += "  " + var + " = " + val + ";\n";
		}
		if (!args.empty()) args.resize(args.size() - 2);
		string signature = declarations + "\n[domain(\"" + domain + "\")]\nvoid main(\n" + args + ")\n{\n" + locals;
		mOutput.insert(mOutput.end(), signature.begin(), signature.end());
	}

	void WriteHullSignature(Shader *shader)
	{
		mIntegerOutputs.clear();
		mOutputRegisterType.clear();
		mRemappedOutputRegisters.clear();
		mSV_Position.clear();
		const ShaderInfo &info = *shader->sInfo;
		uint32_t inCP = 0, outCP = 0;
		string domain = "tri", partitioning = "integer", outPrim = "triangle_cw";
		bool hasMaxTess = false;
		float maxTess = 0.0f;
		string declarations;
		for (const Declaration &decl : shader->asPhase[HS_GLOBAL_DECL].ppsDecl[0])
		{
			if (decl.eOpcode == OPCODE_DCL_INPUT_CONTROL_POINT_COUNT)
				inCP = decl.value.ui32MaxOutputVertexCount;
			else if (decl.eOpcode == OPCODE_DCL_OUTPUT_CONTROL_POINT_COUNT)
				outCP = decl.value.ui32MaxOutputVertexCount;
			else if (decl.eOpcode == OPCODE_DCL_TESS_DOMAIN)
			{
				if (decl.value.eTessDomain == TESSELLATOR_DOMAIN_QUAD) domain = "quad";
				else if (decl.value.eTessDomain == TESSELLATOR_DOMAIN_ISOLINE) domain = "isoline";
				else domain = "tri";
			}
			else if (decl.eOpcode == OPCODE_DCL_TESS_PARTITIONING)
			{
				if (decl.value.eTessPartitioning == TESSELLATOR_PARTITIONING_POW2) partitioning = "pow2";
				else if (decl.value.eTessPartitioning == TESSELLATOR_PARTITIONING_FRACTIONAL_ODD) partitioning = "fractional_odd";
				else if (decl.value.eTessPartitioning == TESSELLATOR_PARTITIONING_FRACTIONAL_EVEN) partitioning = "fractional_even";
				else partitioning = "integer";
			}
			else if (decl.eOpcode == OPCODE_DCL_TESS_OUTPUT_PRIMITIVE)
			{
				if (decl.value.eTessOutPrim == TESSELLATOR_OUTPUT_POINT) outPrim = "point";
				else if (decl.value.eTessOutPrim == TESSELLATOR_OUTPUT_LINE) outPrim = "line";
				else if (decl.value.eTessOutPrim == TESSELLATOR_OUTPUT_TRIANGLE_CCW) outPrim = "triangle_ccw";
				else outPrim = "triangle_cw";
			}
			else if (decl.eOpcode == OPCODE_DCL_HS_MAX_TESSFACTOR)
			{
				hasMaxTess = true;
				maxTess = decl.value.fMaxTessFactor;
			}
			else if (decl.eOpcode == OPCODE_CUSTOMDATA && decl.ui32NumOperands)
			{
				auto needsBits = [](uint32_t word) { return word != 0 && !(word & 0x7f800000); };
				for (uint32_t i = 0; i < decl.ui32NumOperands; ++i)
				{
					const ICBVec4 &v = decl.asImmediateConstBuffer[i];
					if (needsBits(v.a) || needsBits(v.b) || needsBits(v.c) || needsBits(v.d))
						mIntegerICB = true;
				}
				auto literal = [&](uint32_t bits) { return mIntegerICB ? to_string(bits) + "u" : floatLiteral(bits); };
				string type = mIntegerICB ? "uint4" : "float4";
				declarations += "static const " + type + " icb[] = {\n";
				for (uint32_t i = 0; i < decl.ui32NumOperands; ++i)
				{
					const ICBVec4 &v = decl.asImmediateConstBuffer[i];
					declarations += "  " + type + "(" + literal(v.a) + ", " + literal(v.b) + ", " + literal(v.c) + ", " + literal(v.d) + ")";
					declarations += i + 1 == decl.ui32NumOperands ? "\n" : ",\n";
				}
				declarations += "};\n\n";
			}
		}

		nativeUintInputs.insert("vOutputControlPointID");
		nativeUintInputs.insert("vForkInstanceID");
		nativeUintInputs.insert("vJoinInstanceID");
		nativeUintInputs.insert("vPrim");

		// Input control point struct (ISGN).
		uint32_t inSlots = 0;
		string inUnpackCtrl, inUnpackPatch;
		if (info.ui32NumInputSignatures)
		{
			const auto sep = SeparateFields(info.psInputSignatures, info.ui32NumInputSignatures);
			declarations += "struct HSInput {\n";
			for (uint32_t i = 0; i < info.ui32NumInputSignatures; ++i)
			{
				const auto &p = info.psInputSignatures[i];
				if (p.ui32Register >= 32) continue;
				string mask;
				for (int lane = 0; lane < 4; ++lane)
					if (p.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
				string type = p.eComponentType == INOUT_COMPONENT_UINT32 ? "uint" : p.eComponentType == INOUT_COMPONENT_SINT32 ? "int" : "float";
				string field = "value" + to_string(i);
				declarations += "  " + type + (mask.size() > 1 ? to_string(mask.size()) : "") + " " + field + (sep.count(i) ? "[1] : " : " : ") + p.SemanticName + to_string(p.ui32SemanticIndex) + ";\n";
				if (sep.count(i)) field += "[0]";
				inSlots = max(inSlots, p.ui32Register + 1);
				string val = "ip[i]." + field;
				if (type != "float") val = "asfloatbits(" + val + ")";
				inUnpackCtrl += "    v[i][" + to_string(p.ui32Register) + "]." + mask + " = " + val + ";\n";
				inUnpackPatch += "    vicp[i][" + to_string(p.ui32Register) + "]." + mask + " = " + val + ";\n";
			}
			declarations += "};\n\n";
		}

		// Output control point struct (OSGN).
		uint32_t outSlots = 0;
		string outUnpackPatch, ctrlLocals, ctrlReturn, passthroughBody;
		set<uint32_t> declaredCtrlOut;
		if (info.ui32NumOutputSignatures)
		{
			for (uint32_t i = 0; i < info.ui32NumOutputSignatures; ++i)
			{
				const auto &p = info.psOutputSignatures[i];
				if (p.ui32Register < 32 && p.eComponentType != INOUT_COMPONENT_FLOAT32)
					mIntegerOutputs.insert(p.ui32Register);
			}
			const auto sep = SeparateFields(info.psOutputSignatures, info.ui32NumOutputSignatures);
			declarations += "struct HSOutput {\n";
			ctrlReturn += "  {\n  HSOutput _out = (HSOutput)0;\n";
			passthroughBody += "  HSOutput _out = (HSOutput)0;\n";
			for (uint32_t i = 0; i < info.ui32NumOutputSignatures; ++i)
			{
				const auto &p = info.psOutputSignatures[i];
				if (p.ui32Register >= 32) continue;
				string mask;
				for (int lane = 0; lane < 4; ++lane)
					if (p.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
				string type = p.eComponentType == INOUT_COMPONENT_UINT32 ? "uint" : p.eComponentType == INOUT_COMPONENT_SINT32 ? "int" : "float";
				string field = "value" + to_string(i);
				declarations += "  " + type + (mask.size() > 1 ? to_string(mask.size()) : "") + " " + field + (sep.count(i) ? "[1] : " : " : ") + p.SemanticName + to_string(p.ui32SemanticIndex) + ";\n";
				if (sep.count(i)) field += "[0]";
				outSlots = max(outSlots, p.ui32Register + 1);
				const bool isIntReg = mIntegerOutputs.count(p.ui32Register) != 0;
				if (declaredCtrlOut.insert(p.ui32Register).second)
					ctrlLocals += string(isIntReg ? "  uint4 o" : "  float4 o") + to_string(p.ui32Register) + " = 0;\n";
				string outVal = "o" + to_string(p.ui32Register) + "." + mask;
				if (isIntReg && type == "float") outVal = "asfloat(" + outVal + ")";
				else if (type != "float") outVal = "as" + type + "(" + outVal + ")";
				ctrlReturn += "  _out." + field + " = " + outVal + ";\n";
				string opVal = "op[j]." + field;
				if (type != "float") opVal = "asfloatbits(" + opVal + ")";
				outUnpackPatch += "    vocp[j][" + to_string(p.ui32Register) + "]." + mask + " = " + opVal + ";\n";
				// Match passthrough output field to input field by semantic name+index.
				for (uint32_t j = 0; j < info.ui32NumInputSignatures; ++j)
				{
					const auto &ip = info.psInputSignatures[j];
					if (ip.SemanticName == p.SemanticName && ip.ui32SemanticIndex == p.ui32SemanticIndex)
					{
						string inField = "value" + to_string(j);
						const auto inSep = SeparateFields(info.psInputSignatures, info.ui32NumInputSignatures);
						if (inSep.count(j)) inField += "[0]";
						passthroughBody += "  _out." + field + " = ip[vOutputControlPointID]." + inField + ";\n";
						break;
					}
				}
			}
			declarations += "};\n\n";
			ctrlReturn += "  return _out;\n  }\n";
			passthroughBody += "  return _out;\n";
		}

		// Patch constant struct (PCSG).
		uint32_t patchSlots = 0;
		string patchPack;
		if (info.ui32NumPatchConstantSignatures)
		{
			vector<InOutSignature> tessFactors, insideFactors, userPatches;
			for (uint32_t i = 0; i < info.ui32NumPatchConstantSignatures; ++i)
			{
				const auto &p = info.psPatchConstantSignatures[i];
				if (p.SemanticName == "SV_TessFactor") tessFactors.push_back(p);
				else if (p.SemanticName == "SV_InsideTessFactor") insideFactors.push_back(p);
				else userPatches.push_back(p);
			}
			auto bySemIdx = [](const InOutSignature &a, const InOutSignature &b) { return a.ui32SemanticIndex < b.ui32SemanticIndex; };
			sort(tessFactors.begin(), tessFactors.end(), bySemIdx);
			sort(insideFactors.begin(), insideFactors.end(), bySemIdx);

			declarations += "struct HSPatch {\n";
			if (!tessFactors.empty())
			{
				declarations += "  float edges[" + to_string(tessFactors.size()) + "] : SV_TessFactor;\n";
				for (size_t i = 0; i < tessFactors.size(); ++i)
				{
					const auto &p = tessFactors[i];
					patchSlots = max(patchSlots, p.ui32Register + 1);
					string mask;
					for (int lane = 0; lane < 4; ++lane)
						if (p.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
					patchPack += "  _patch.edges[" + to_string(i) + "] = o[" + to_string(p.ui32Register) + "]." + mask + ";\n";
				}
			}
			if (!insideFactors.empty())
			{
				if (insideFactors.size() == 1)
					declarations += "  float inside : SV_InsideTessFactor;\n";
				else
					declarations += "  float inside[" + to_string(insideFactors.size()) + "] : SV_InsideTessFactor;\n";
				for (size_t i = 0; i < insideFactors.size(); ++i)
				{
					const auto &p = insideFactors[i];
					patchSlots = max(patchSlots, p.ui32Register + 1);
					string mask;
					for (int lane = 0; lane < 4; ++lane)
						if (p.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
					string dst = insideFactors.size() == 1 ? "_patch.inside" : ("_patch.inside[" + to_string(i) + "]");
					patchPack += "  " + dst + " = o[" + to_string(p.ui32Register) + "]." + mask + ";\n";
				}
			}
			const auto sepPC = SeparatePatchConstants(userPatches, info.psPatchConstantSignatures, info.ui32NumPatchConstantSignatures);
			for (uint32_t i = 0; i < userPatches.size(); ++i)
			{
				const auto &p = userPatches[i];
				patchSlots = max(patchSlots, p.ui32Register + 1);
				string mask;
				for (int lane = 0; lane < 4; ++lane)
					if (p.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
				string type = p.eComponentType == INOUT_COMPONENT_UINT32 ? "uint" : p.eComponentType == INOUT_COMPONENT_SINT32 ? "int" : "float";
				string field = "patchVal" + to_string(i);
				declarations += "  " + type + (mask.size() > 1 ? to_string(mask.size()) : "") + " " + field + (sepPC.count(i) ? "[1] : " : " : ") + p.SemanticName + to_string(p.ui32SemanticIndex) + ";\n";
				if (sepPC.count(i)) field += "[0]";
				string val = "o[" + to_string(p.ui32Register) + "]." + mask;
				if (type != "float") val = "as" + type + "(" + val + ")";
				patchPack += "  _patch." + field + " = " + val + ";\n";
			}
			declarations += "};\n\n";
		}

		// Build patch constant function header/footer.
		mHullPatchFuncHeader = "HSPatch PatchConstantFunc(\n  InputPatch<HSInput, " + to_string(inCP) + "> ip,\n  OutputPatch<HSOutput, " + to_string(outCP) + "> op,\n  uint vPrim : SV_PrimitiveID)\n{\n";
		if (inSlots && inCP)
		{
			mHullPatchFuncHeader += "  float4 vicp[" + to_string(inCP) + "][" + to_string(inSlots) + "];\n";
			mHullPatchFuncHeader += "  [unroll] for (int i = 0; i < " + to_string(inCP) + "; ++i) {\n" + inUnpackPatch + "  }\n";
		}
		if (outSlots && outCP)
		{
			mHullPatchFuncHeader += "  float4 vocp[" + to_string(outCP) + "][" + to_string(outSlots) + "];\n";
			mHullPatchFuncHeader += "  [unroll] for (int j = 0; j < " + to_string(outCP) + "; ++j) {\n" + outUnpackPatch + "  }\n";
		}
		if (patchSlots)
			mHullPatchFuncHeader += "  float4 o[" + to_string(patchSlots) + "] = (float4[" + to_string(patchSlots) + "])0;\n";
		mHullPatchFuncFooter = "  HSPatch _patch = (HSPatch)0;\n" + patchPack + "  return _patch;\n";

		mHullHasCtrlPhase = shader->asPhase[HS_CTRL_POINT_PHASE].ui32InstanceCount > 0 &&
			!shader->asPhase[HS_CTRL_POINT_PHASE].ppsInst[0].empty();
		string attrs = "[domain(\"" + domain + "\")]\n"
			"[partitioning(\"" + partitioning + "\")]\n"
			"[outputtopology(\"" + outPrim + "\")]\n"
			"[outputcontrolpoints(" + to_string(outCP) + ")]\n"
			"[patchconstantfunc(\"PatchConstantFunc\")]\n";
		if (hasMaxTess)
			attrs += "[maxtessfactor(" + floatLiteral(*reinterpret_cast<const uint32_t*>(&maxTess)) + ")]\n";

		string sig = declarations + attrs + "HSOutput main(\n  InputPatch<HSInput, " + to_string(inCP) + "> ip,\n  uint vOutputControlPointID : SV_OutputControlPointID,\n  uint vPrim : SV_PrimitiveID)\n{\n";
		if (mHullHasCtrlPhase)
		{
			if (inSlots && inCP)
			{
				sig += "  float4 v[" + to_string(inCP) + "][" + to_string(inSlots) + "];\n";
				sig += "  [unroll] for (int i = 0; i < " + to_string(inCP) + "; ++i) {\n" + inUnpackCtrl + "  }\n";
			}
			sig += ctrlLocals;
			mOutputAssignments = ctrlReturn;
			mInHullPatchFunc = false;
		}
		else
		{
			sig += passthroughBody + "}\n\n" + mHullPatchFuncHeader;
			mOutputAssignments.clear();
			mInHullPatchFunc = true;
		}
		mOutput.insert(mOutput.end(), sig.begin(), sig.end());
	}

	// One DXBC register can hold several independent semantics. Assemble its
	// lanes before the first instruction and unpack them on every return.
	void WriteDX11Signature(Shader *shader)
	{
		// TODO: Check the remaining signature differences after recompilation. FXC compacts gaps in vertex inputs
		// and can move SV_IsFrontFace out of a packed register. Distinguish linkage changes from SV_Target metadata
		// differences. Add regression cases for sparse inputs and packed system values before changing the layout.
		if (shader->eShaderType == GEOMETRY_SHADER) return WriteGeometrySignature(shader);
		if (shader->eShaderType == DOMAIN_SHADER) return WriteDomainSignature(shader);
		if (shader->eShaderType == HULL_SHADER) return WriteHullSignature(shader);
		mIntegerOutputs.clear();
		string attributes, args, generatedInputs, locals, subGlobals, subForwardDecls;
		const ShaderInfo &info = *shader->sInfo;
		if (mHasSubroutines)
		{
			set<uint32_t> labelIds;
			for (const Instruction &inst : shader->asPhase[MAIN_PHASE].ppsInst[0])
				if (inst.eOpcode == OPCODE_LABEL && inst.ui32NumOperands >= 1 && inst.asOperands[0].eType == OPERAND_TYPE_LABEL)
					labelIds.insert(inst.asOperands[0].ui32RegisterNumber);
			for (uint32_t id : labelIds)
				subForwardDecls += "void _sub_l" + to_string(id) + "();\n";
		}
		for (const Declaration &decl : shader->asPhase[MAIN_PHASE].ppsDecl[0])
		{
			if (decl.eOpcode == OPCODE_DCL_THREAD_GROUP)
			{
				const auto &threads = decl.value.aui32WorkGroupSize;
				multiThreadGroup = threads[0] * threads[1] * threads[2] > 1;
				attributes += "[numthreads(" + to_string(threads[0]) + ", " + to_string(threads[1]) + ", " + to_string(threads[2]) + ")]\n";
			}
			if (decl.eOpcode == OPCODE_DCL_GLOBAL_FLAGS && (decl.value.ui32GlobalFlags & GLOBAL_FLAG_FORCE_EARLY_DEPTH_STENCIL))
				attributes += "[earlydepthstencil]\n";

			// Compute system values and rasterizer coverage have no ordinary signature slot.
			if (decl.eOpcode != OPCODE_DCL_INPUT) continue;
			string reg, semantic;
			string width = "3";
			switch (decl.asOperands[0].eType)
			{
				case OPERAND_TYPE_INPUT_THREAD_ID: reg = "vThreadID"; semantic = "SV_DispatchThreadID"; break;
				case OPERAND_TYPE_INPUT_THREAD_GROUP_ID: reg = "vThreadGroupID"; semantic = "SV_GroupID"; break;
				case OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP: reg = "vThreadIDInGroup"; semantic = "SV_GroupThreadID"; break;
				case OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP_FLATTENED: reg = "vThreadIDInGroupFlattened"; semantic = "SV_GroupIndex"; width.clear(); break;
				case OPERAND_TYPE_INPUT_COVERAGE_MASK: reg = "vCoverage"; semantic = "SV_Coverage"; width.clear(); break;
				case OPERAND_TYPE_INNER_COVERAGE: reg = "vInnerCoverage"; semantic = "SV_InnerCoverage"; width.clear(); break;
				default: continue;
			}
			string &inputs = (semantic == "SV_Coverage" || semantic == "SV_InnerCoverage") ? generatedInputs : args;
			if (mHasSubroutines)
			{
				const string fullType = "uint" + width;
				subGlobals += "static " + fullType + " " + reg + ";\n";
				inputs += "  " + fullType + " in_" + reg + " : " + semantic + ",\n";
				locals += "  " + reg + " = in_" + reg + ";\n";
				mRuntimeInput = "in_" + reg + (width.empty() ? "" : ".x");
			}
			else
			{
				inputs += "  uint" + width + " " + reg + " : " + semantic + ",\n";
				mRuntimeInput = reg + (width.empty() ? "" : ".x");
			}
			nativeUintInputs.insert(reg);
		}

		if (shader->eShaderType == COMPUTE_SHADER)
		{
			// A per-thread input can make FXC treat a constant loop bound around a barrier as divergent.
			const auto &instructions = shader->asPhase[MAIN_PHASE].ppsInst[0];
			const bool needsUniform = mRuntimeInput.empty() || any_of(instructions.begin(), instructions.end(),
				[](const Instruction &i) { return i.eOpcode == OPCODE_SYNC; });
			if (needsUniform && any_of(instructions.begin(), instructions.end(),
				[](const Instruction &i) { return i.eOpcode == OPCODE_MOV && !i.bSaturate && hasSubnormalLiteral(i.asOperands[1]); }))
			{
				if (args.find("SV_GroupID") == string::npos)
				{
					if (mHasSubroutines)
					{
						subGlobals += "static uint3 vThreadGroupID;\n";
						args += "  uint3 in_vThreadGroupID : SV_GroupID,\n";
						locals += "  vThreadGroupID = in_vThreadGroupID;\n";
					}
					else
					{
						args += "  uint3 vThreadGroupID : SV_GroupID,\n";
					}
					nativeUintInputs.insert("vThreadGroupID");
				}
				mRuntimeInput = mHasSubroutines ? "in_vThreadGroupID.x" : "vThreadGroupID.x";
			}
		}

		auto emit = [&](const InOutSignature *sig, uint32_t count, bool output)
		{
			map<uint32_t, int> uses;
			set<uint32_t> read;
			for (uint32_t i = 0; i < count; ++i)
			{
				++uses[sig[i].ui32Register];
				if (sig[i].ui32ReadWriteMask) read.insert(sig[i].ui32Register);
			}
			set<string> declared;
			set<uint32_t> separate;
			map<uint32_t, string> groups;
			if ((output && shader->eShaderType == VERTEX_SHADER) || (!output && shader->eShaderType == PIXEL_SHADER))
				separate = SeparateFields(sig, count);
			// Unused PS inputs have no interpolation declaration. Keep both halves
			// of a packed register together without touching any live interpolant.
			if (!output && shader->eShaderType == PIXEL_SHADER)
			{
				for (uint32_t i : separate)
				{
					const auto &p = sig[i];
					if (p.eComponentType == INOUT_COMPONENT_FLOAT32 && uses[p.ui32Register] > 1 && !read.count(p.ui32Register))
						groups[p.ui32Register] = "centroid ";
				}
			}
			if (output && shader->eShaderType == VERTEX_SHADER)
			{
				// FXC can move the second field of a packed slot into an earlier hole, even
				// if the first field is an array. Group the whole slot on the producer.
				// The pixel shader specifies the actual interpolation mode.
				for (uint32_t i = 0; i < count; ++i)
				{
					const auto &p = sig[i];
					if (uses[p.ui32Register] < 2 || p.eSystemValueType != NAME_UNDEFINED) continue;
					if (p.eComponentType != INOUT_COMPONENT_FLOAT32)
						groups[p.ui32Register] = "nointerpolation ";
					else if (separate.count(i) && !groups.count(p.ui32Register))
						groups[p.ui32Register] = "centroid ";
				}
			}
			if (output)
			{
				for (uint32_t i = 0; i < count; ++i)
					if (sig[i].ui32Register != UINT32_MAX && sig[i].eComponentType != INOUT_COMPONENT_FLOAT32)
						mIntegerOutputs.insert(sig[i].ui32Register);
			}
			for (uint32_t i = 0; i < count; ++i)
			{
				const auto &param = sig[i];
				const uint32_t slot = param.ui32Register;
				string reg = (output ? "o" : "v") + to_string(slot);
				string mask;
				for (int lane = 0; lane < 4; ++lane)
					if (param.ui32Mask & (1 << lane)) mask += "xyzw"[lane];
				string semantic = param.SemanticName;
				if (slot == UINT32_MAX)
				{
					if (!_stricmp(semantic.c_str(), "SV_Depth")) reg = "oDepth";
					else if (!_stricmp(semantic.c_str(), "SV_DepthGreaterEqual")) reg = "oDepthGE";
					else if (!_stricmp(semantic.c_str(), "SV_DepthLessEqual")) reg = "oDepthLE";
					else if (!_stricmp(semantic.c_str(), "SV_Coverage")) reg = output ? "oMask" : "vCoverage";
					else if (!_stricmp(semantic.c_str(), "SV_StencilRef")) reg = "oStencilRef";
					else if (!_stricmp(semantic.c_str(), "SV_PrimitiveID")) reg = "vPrim";
					else { logDecompileError("Unknown system value " + semantic); continue; }
					if (!output && reg == "vCoverage" && nativeUintInputs.count("vCoverage")) continue;
					mask = "x";
				}
				else
					semantic += to_string(param.ui32SemanticIndex);

				const bool face = !output && param.eSystemValueType == NAME_IS_FRONT_FACE;
				string type = face ? "bool" : param.eComponentType == INOUT_COMPONENT_UINT32 ? "uint" :
					param.eComponentType == INOUT_COMPONENT_SINT32 ? "int" : "float";
				string width = mask.size() > 1 ? to_string(mask.size()) : "";
				string qualifier = output ? "out " : slot != UINT32_MAX ? GetInterpolation(shader, reg) : "";
				if (groups.count(slot) && (output || qualifier.empty())) qualifier += groups.at(slot);
				const bool array = separate.count(i) && !groups.count(slot);
				const bool isIntOutput = output && slot != UINT32_MAX && mIntegerOutputs.count(slot) != 0;
				const bool alias = array || type != "float" || isIntOutput || (slot != UINT32_MAX && (uses[slot] > 1 || mask != string("xyzw", mask.size())));
				string name = reg;
				if (alias)
				{
					name = (output ? "out_" : "in_") + reg + "_" + mask;
					if (output && reg == "oStencilRef")
					{
						if (mHasSubroutines) subGlobals += "static float " + reg + ";\n";
						else locals += "  float " + reg + " = 0;\n";
						mOutputAssignments += "  " + name + " = asuint(" + reg + ");\n";
					}
					else
					{
						if (declared.insert(reg).second)
						{
							const char *regType = isIntOutput ? "uint4 " : "float4 ";
							if (mHasSubroutines) subGlobals += string("static ") + regType + reg + ";\n";
							else locals += string("  ") + regType + reg + " = 0;\n";
						}
						string lanes = reg + "." + mask;
						string field = array ? name + "[0]" : name;
						if (output)
						{
							string value = (isIntOutput && type == "float") ? ("asfloat(" + lanes + ")")
								: (type != "float" ? ("as" + type + "(" + lanes + ")") : lanes);
							mOutputAssignments += "  " + field + " = " + value + ";\n";
						}
						else
						{
							string value = type == "float" ? field : face ? "asfloat(" + field + " ? ~0u : 0u)" : "asfloatbits(" + field + ")";
							locals += "  " + lanes + " = " + value + ";\n";
						}
					}
				}
				else if (mHasSubroutines)
				{
					name = (output ? "out_" : "in_") + reg;
					if (declared.insert(reg).second)
						subGlobals += "static " + type + width + " " + reg + ";\n";
					if (output)
						mOutputAssignments += "  " + name + " = " + reg + ";\n";
					else
						locals += "  " + reg + " = " + name + ";\n";
				}
				if (!output && !face && mRuntimeInput.empty() && param.ui32ReadWriteMask)
					mRuntimeInput = "asuint(" + name + (array ? "[0].x)" : ".x)");
				// FXC expects rasterizer-generated inputs after all interpolants, even when packed into an earlier slot.
				bool generated = !output && shader->eShaderType == PIXEL_SHADER && (face || param.eSystemValueType == NAME_SAMPLE_INDEX ||
					param.eSystemValueType == NAME_PRIMITIVE_ID || reg == "vCoverage");
				string &parameters = generated ? generatedInputs : args;
				parameters += "  " + qualifier + type + width + " " + name + (array ? "[1] : " : " : ") + semantic + ",\n";
				if (output)
				{
					if (!_stricmp(param.SemanticName.c_str(), "SV_Position")) mSV_Position = reg;
					mOutputRegisterType[reg] = alias ? DT_float4 : TranslateType((type + width).c_str());
				}
			}
		};
		emit(info.psInputSignatures, info.ui32NumInputSignatures, false);
		args += generatedInputs;
		emit(info.psOutputSignatures, info.ui32NumOutputSignatures, true);
		if (!args.empty()) args.resize(args.size() - 2);
		string signature = "\n";
		if (mHasSubroutines)
		{
			signature += subGlobals + subForwardDecls + "\n";
			mSubroutineDeclBackOffset = (attributes + "void main(\n" + args + ")\n{\n" + locals).size() + 1;
		}
		signature += attributes + "void main(\n" + args + ")\n{\n" + locals;
		mOutput.insert(mOutput.end(), signature.begin(), signature.end());
	}

	// Input signature:
	//
	// Name                 Index   Mask Register SysValue  Format   Used
	// -------------------- ----- ------ -------- -------- ------- ------
	// TEXCOORD                 0   xy          0     NONE   float   xy  
	// TEXCOORD                 1   xy          1     NONE   float   xy  
	// COLOR                    3   xyz         2     NONE   float   xyz 

	void ParseInputSignature(Shader *shader, const char *c, size_t size)
	{
		// DataType is not used here, just a convenience for calling SkipPacking.
		map<string, DataType> usedInputRegisters;

		mRemappedInputRegisters.clear();
		// Write header.  Extra space handles odd case for no input and no output sections.
		const char *inputHeader = "\nvoid main(\n";
		mOutput.insert(mOutput.end(), inputHeader, inputHeader + strlen(inputHeader));

		// Read until header.
		const char *headerid = "// Input signature:";
		size_t pos = 0;
		while (pos < size - strlen(headerid))
		{
			if (!strncmp(c + pos, headerid, strlen(headerid)))
				break;
			else
			{
				NextLine(c, pos, size);
			}
		}
		if (pos >= size - strlen(headerid)) return;
		// Skip header.
		for (int i = 0; i < 4; ++i)
		{
			NextLine(c, pos, size);
		}
		// Read list.
		while (pos < size)
		{
			char name[256], mask[16], format[16], format2[16];
			int index, slot; format[0] = 0; mask[0] = 0;
			if (!strncmp(c + pos, "// no Input", strlen("// no Input")))
				break;
			int numRead = sscanf_s(c + pos, "// %s %d %s %d %s %s",
				name, UCOUNTOF(name), &index, mask, UCOUNTOF(mask), &slot, format2, UCOUNTOF(format2), format, UCOUNTOF(format));
			if (numRead != 6)
			{
				logDecompileError("Error parsing input signature: " + string(c + pos, min(size - pos, size_t(80))));
				return;
			}
			// finish type.
			if (SkipPacking(c + pos, usedInputRegisters))
				sprintf(format2, "%s%d", format, 4);				// force to float4
			else
				if (strlen(mask) > 1)
					sprintf(format2, "%s%d", format, (int)strlen(mask));	// e.g. float2
				else
					strcpy(format2, format);
			// Already used?
			char registerName[32];
			sprintf(registerName, "v%d", slot);
			string regNameStr = registerName;
			map<string, DataType>::iterator i = usedInputRegisters.find(regNameStr);
			if (i != usedInputRegisters.end())
			{
				sprintf(registerName, "w%d.", slot);
				const char *INDEX_MASK = "xyzw";
				string newName = registerName;
				for (size_t j = 0; j < strlen(mask); ++j)
					newName.push_back(INDEX_MASK[j]);
				mRemappedInputRegisters.push_back(pair<string, string>(regNameStr + "." + string(mask), newName));
				if (strlen(mask) > 1)
				{
					for (size_t j = 0; j < strlen(mask); ++j)
					{
						newName = registerName;
						newName.push_back(INDEX_MASK[j]);
						string oldName = regNameStr + ".";
						oldName.push_back(mask[j]);
						mRemappedInputRegisters.push_back(pair<string, string>(oldName, newName));
					}
				}
				sprintf(registerName, "w%d", slot);
				regNameStr = registerName;
			}
			else
			{
				usedInputRegisters[regNameStr] = TranslateType(format2);
			}

			// Now adding interpolation modifiers like 'centroid' as fetched from James-Jones input
			string modifier = GetInterpolation(shader, regNameStr);

			// Write, e.g.  centroid  float4 v4 : TEXCOORD2,
			char buffer[256];
			sprintf(buffer, "  %s%s %s : %s%d,\n", modifier.c_str(), format2, regNameStr.c_str(), name, index);
			mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			NextLine(c, pos, size);
			// End?
			if (!strncmp(c + pos, "//\n", 3) || !strncmp(c + pos, "//\r", 3))
				break;
		}
	}

	void ParseOutputSignature(const char *c, size_t size)
	{
		mOutputRegisterType.clear();
		mRemappedOutputRegisters.clear();
		mSV_Position.clear();
		// Read until header.
		const char *headerid = "// Output signature:";
		size_t pos = 0;
		while (pos < size - strlen(headerid))
		{
			if (!strncmp(c + pos, headerid, strlen(headerid)))
				break;
			else
			{
				NextLine(c, pos, size);
			}
		}
		if (pos >= size - strlen(headerid)) return;
		// Skip header.
		for (int i = 0; i < 4; ++i)
		{
			NextLine(c, pos, size);
		}
		// Read list.
		while (pos < size)
		{
			char name[256], mask[16], format[16], format2[16];
			int index, slot; format[0] = 0; mask[0] = 0;
			if (!strncmp(c + pos, "// no Output", strlen("// no Output")))
				break;

			// Name                 Index   Mask Register SysValue  Format   Used
			// -------------------- ----- ------ -------- -------- ------- ------
			// SV_Target                0   xyzw        0   TARGET   float   xyzw
			int numRead = sscanf_s(c + pos, "// %s %d %s %d %s %s",
				name, UCOUNTOF(name), &index, mask, UCOUNTOF(mask), &slot, format2, UCOUNTOF(format2), format, UCOUNTOF(format));
			if (numRead == 6)
			{
				// finish type.
				if (SkipPacking(c + pos, mOutputRegisterType))
					sprintf(format2, "%s%d", format, 4);				// force to float4
				else
					if (strlen(mask) > 1)
						sprintf(format2, "%s%d", format, (int)strlen(mask));	// e.g. float2
					else
						strcpy(format2, format);
				// Already used?
				char registerName[32];
				sprintf(registerName, "o%d", slot);
				string regNameStr = registerName;
				map<string, DataType>::iterator i = mOutputRegisterType.find(regNameStr);
				if (i != mOutputRegisterType.end())
				{
					sprintf(registerName, "p%d.", slot);
					const char *INDEX_MASK = "xyzw";
					string newName = registerName;
					for (size_t j = 0; j < strlen(mask); ++j)
						newName.push_back(INDEX_MASK[j]);
					mRemappedOutputRegisters[regNameStr + "." + string(mask)] = newName;
					if (strlen(mask) > 1)
					{
						for (size_t j = 0; j < strlen(mask); ++j)
						{
							newName = registerName;
							newName.push_back(INDEX_MASK[j]);
							string oldName = regNameStr + ".";
							oldName.push_back(mask[j]);
							mRemappedOutputRegisters[oldName] = newName;
						}
					}
					sprintf(registerName, "p%d", slot);
					regNameStr = registerName;
				}
				// Write.
				char buffer[256];
				sprintf(buffer, "  out %s %s : %s%d,\n", format2, regNameStr.c_str(), name, index);
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
				if (!strcmp(name, "SV_Position"))
					mSV_Position = regNameStr;
				mOutputRegisterType[regNameStr] = TranslateType(format2);
			}
			else if (numRead == 3)
			{
				char reg[64];
				char sysValue[64];
				char buffer[256];
				// Name                 Index   Mask Register SysValue  Format   Used
				// -------------------- ----- ------ -------- -------- ------- ------
				// SV_Depth                 0    N/A   oDepth    DEPTH   float    YES
				numRead = sscanf_s(c + pos, "// %s %d %s %s %s %s",
					name, UCOUNTOF(name), &index, mask, UCOUNTOF(mask), reg, UCOUNTOF(reg), sysValue, UCOUNTOF(sysValue), format, UCOUNTOF(format));
				sprintf(buffer, "  out %s %s : %s,\n", format, reg, name);
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
			if (numRead != 6)
			{
				logDecompileError("Error parsing output signature: " + string(c + pos, min(size - pos, size_t(80))));
				break;
			}
			NextLine(c, pos, size);
			// End?
			if (!strncmp(c + pos, "//\n", 3) || !strncmp(c + pos, "//\r", 3))
				break;
		}
		// Write footer.
		mOutput.pop_back();
		mOutput.pop_back();
		const char *mainFooter = ")\n{\n";
		mOutput.insert(mOutput.end(), mainFooter, mainFooter + strlen(mainFooter));
	}

	void WriteZeroOutputSignature(const char *c, size_t size)
	{
		// Read until header.
		const char *headerid = "// Output signature:";
		size_t pos = 0;
		while (pos < size - strlen(headerid))
		{
			if (!strncmp(c + pos, headerid, strlen(headerid)))
				break;
			else
			{
				NextLine(c, pos, size);
			}
		}
		if (pos >= size - strlen(headerid)) return;
		// Skip header.
		for (int i = 0; i < 4; ++i)
		{
			NextLine(c, pos, size);
		}
		// Read list.
		set<string> outputRegister;
		while (pos < size)
		{
			char name[256], mask[16], format[16], format2[16];
			int index, slot; format[0] = 0; mask[0] = 0;
			if (!strncmp(c + pos, "// no Output", strlen("// no Output")))
				break;
			int numRead = sscanf_s(c + pos, "// %s %d %s %d %s %s",
				name, UCOUNTOF(name), &index, mask, UCOUNTOF(mask), &slot, format2, UCOUNTOF(format2), format, UCOUNTOF(format));
			if (numRead == 6)
			{
				// Already used?
				char registerName[32];
				sprintf(registerName, "o%d", slot);
				string regNameStr = registerName;
				set<string>::iterator i = outputRegister.find(regNameStr);
				if (i != outputRegister.end())
				{
					sprintf(registerName, "p%d", slot);
					regNameStr = registerName;
				}
				else
				{
					outputRegister.insert(regNameStr);
				}
				// Write.
				char buffer[256];
				sprintf(buffer, "  %s = 0;\n", regNameStr.c_str());
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
			else if (numRead == 3)
			{
				char sysValue[64];
				int numRead = sscanf_s(c + pos, "// %s %d %s %s %s %s",
					name, UCOUNTOF(name), &index, mask, UCOUNTOF(mask), sysValue, UCOUNTOF(sysValue), format2, UCOUNTOF(format2), format, UCOUNTOF(format));
				// Write.
				char buffer[256];
				sprintf(buffer, "  %s = 0;\n", sysValue);
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
			if (numRead != 6)
			{
				logDecompileError("Error parsing output signature: " + string(c + pos, min(size - pos, size_t(80))));
				break;
			}
			NextLine(c, pos, size);
			// End?
			if (!strncmp(c + pos, "//\n", 3) || !strncmp(c + pos, "//\r", 3))
				break;
		}
	}

	//dx9
	size_t getLineEnd(const char * c, size_t size, size_t & pos, bool & foundLineEnd)
	{
		size_t lineStart = pos;
		while (pos < size)
		{
			if (pos < size - 1)
			{
				if (c[pos] == 0x0d && c[pos + 1] == 0x0a)
				{
					// This code path doesn't trigger for me (DarkStarSword).
					// Does this mean that the newline style output from the
					// disassembler can vary? If so, dependent on what?
					foundLineEnd = true;
					pos += 2;
					return pos - lineStart - 2;
					break;
				}
				else if (c[pos] == 0x0a)
				{
					foundLineEnd = true;
					pos += 1;
					return pos - lineStart - 1;
					break;
				}
			}
			pos++;
		}

		return pos;
	}

	void SplitString(const std::string& s, std::vector<std::string>& v, const std::string& c)
	{
		std::string::size_type pos1, pos2;
		pos2 = s.find(c);
		pos1 = 0;
		while (std::string::npos != pos2)
		{
			if (pos2 > pos1) //remove c
			{
				v.push_back(s.substr(pos1, pos2 - pos1));
			}

			pos1 = pos2 + c.size();
			pos2 = s.find(c, pos1);
		}
		if (pos1 != s.length())
			v.push_back(s.substr(pos1));
	}

	void ReadResourceBindingsDX9(const char *c, size_t size)
	{
		mCBufferNames.clear();
		mSamplerNames.clear();
		mSamplerNamesArraySize.clear();
		mSamplerComparisonNames.clear();
		mSamplerComparisonNamesArraySize.clear();
		mTextureNames.clear();
		mTextureNamesArraySize.clear();

		size_t pos = 0;
		bool parseParameters = false;
		bool parseRegisters = false;

		while (pos < size)
		{

			const char * lineStart = c + pos;
			bool foundLineEnd = false;
			size_t lineSize = getLineEnd(c, size, pos, foundLineEnd);


			if (lineSize < 2)
			{
				break;
			}

			//code start
			if (lineStart[0] != '/' || lineStart[1] != '/')
			{
				break;
			}

			const char * headerid = "// Parameters:";
			if (!strncmp(lineStart, headerid, strlen(headerid)))
			{
				parseParameters = true;
				parseRegisters = false;
			}

			headerid = "// Registers:";
			if (!strncmp(lineStart, headerid, strlen(headerid)))
			{
				parseParameters = false;
				parseRegisters = true;
				continue;
			}


			if (parseRegisters)
			{
				char * lineStr = new char[lineSize + 1];
				memcpy(lineStr, lineStart, lineSize);
				lineStr[lineSize] = 0;

				vector<string> result;
				SplitString(lineStr, result, " ");

				if (result.size() != 4)
				{
					delete[] lineStr;
					continue;
				}

				if (result[1] == "Name" || result[3] == "----")
				{
					delete[] lineStr;
					continue;
				}

				if (result[2].c_str()[0] == 's')
				{
					int slot = atoi(&result[2].c_str()[1]);
					mTextureNames[slot] = result[1];
					mTextureNamesArraySize[slot] = 1;
					mTextureType[slot] = "Texture2D<float4>";
				}
				else if (result[2].c_str()[0] == 'c')
				{
					int index = atoi(&result[2].c_str()[1]);
					mUniformNames[index] = result[1];
				}
				if (result[2].c_str()[0] == 'b')
				{
					int index = atoi(&result[2].c_str()[1]);
					mBoolUniformNames[index] = result[2];
				}
			}
		}
	}
	//dx9

	static string resourceFormat(string format)
	{
		if (format == "mixed") return "float";
		if (format.compare(0, 4, "sint") == 0)
			format.erase(0, 1);
		else if (format.compare(0, 5, "snorm") == 0 || format.compare(0, 5, "unorm") == 0)
			format.insert(5, " float");
		return format;
	}

	static string BindingIdentifier(string name)
	{
		for (char &ch : name)
			if (!isalnum(static_cast<unsigned char>(ch))) ch = '_';
		if (!name.empty() && isdigit(static_cast<unsigned char>(name[0]))) name.insert(0, "_");
		return name;
	}

	void ReadResourceBindings(const ShaderInfo &info, const char *c, size_t size)
	{
		mCBufferNames.clear();
		mCBufferIdentifiers.clear();
		bindingAliases.clear();

		// Legacy combined samplers share the texture's name. Reserve texture names
		// before reading the table since samplers normally appear first.
		set<string> originalNames, nonSamplers, used;
		for (uint32_t i = 0; i < info.ui32NumResourceBindings; ++i)
		{
			const auto &binding = info.psResourceBindings[i];
			originalNames.insert(binding.Name);
			if (binding.eType != RTYPE_SAMPLER) nonSamplers.insert(BindingIdentifier(binding.Name));
		}
		for (uint32_t i = 0; i < info.ui32NumConstantBuffers; ++i)
			for (const auto &field : info.psConstantBuffers[i].asVars)
				originalNames.insert(field.Name);

		mSamplerNames.clear();
		mSamplerNamesArraySize.clear();
		mSamplerComparisonNames.clear();
		mSamplerComparisonNamesArraySize.clear();
		mTextureNames.clear();
		mTextureNamesArraySize.clear();
		mUAVNames.clear();
		mUAVNamesArraySize.clear();
		// Read until header.
		const char *headerid = "// Resource Bindings:";
		size_t pos = 0;
		while (pos + strlen(headerid) <= size)
		{
			if (!strncmp(c + pos, headerid, strlen(headerid)))
				break;
			else
			{
				NextLine(c, pos, size);
			}
		}
		if (pos + strlen(headerid) > size) return;
		// Skip header.
		for (int i = 0; i < 4; ++i)
		{
			NextLine(c, pos, size);
		}
		// Read list.
		while (pos < size)
		{
			char name[256], type[16], format[16], dim[16], bind[16];
			int arraySize;
			type[0] = 0;
			int numRead = sscanf_s(c + pos, "// %s %s %s %s %s %d",
				name, UCOUNTOF(name), type, UCOUNTOF(type), format, UCOUNTOF(format), dim, UCOUNTOF(dim),
				bind, UCOUNTOF(bind), &arraySize);

			bool cbArray = false;
			if (model51)
			{
				char physical[48], count[32];
				numRead = sscanf_s(c + pos, "// %s %s %s %s %s %s %s", name, UCOUNTOF(name), type, UCOUNTOF(type),
					format, UCOUNTOF(format), dim, UCOUNTOF(dim), bind, UCOUNTOF(bind), physical, UCOUNTOF(physical), count, UCOUNTOF(count));
				if (numRead != 7) throw runtime_error("Invalid SM5.1 resource binding");
				cbArray = strcmp(count, "1") != 0;
				// Each array occupies one range ID, regardless of the number of descriptors.
				arraySize = 1;
				numRead = 6;
			}
			if (numRead != 6 || arraySize < 1 || arraySize > 128)
			{
				logDecompileError("Error parsing resource declaration: " + string(c + pos, (std::min)(size - pos, size_t(80))));
				return;
			}

			int slot = 0;
			for (int i = 0; i < sizeof(bind) && bind[i]; ++i)
			{
				if (bind[i] >= '0' && bind[i] <= '9')
				{
					slot = atoi(&bind[i]);
					break;
				}
			}

			string bindingName = name;
			string baseName = BindingIdentifier(bindingName);
			bool sampler = !strcmp(type, "sampler") || !strcmp(type, "sampler_c");
			if (BufferMemberName(baseName, slot, false) != baseName || baseName == "main" || baseName == "asfloatbits")
				baseName = "resource_" + baseName;
			if (sampler && (nonSamplers.count(baseName) || baseName == "sampler"))
				baseName += "_s";
			while (used.count(baseName) || (baseName != bindingName && originalNames.count(baseName)))
				baseName += "_";
			used.insert(baseName);
			if (baseName != bindingName)
				bindingAliases += "// " + baseName + " was named " + bindingName + " in reflection.\n";

			if (!strcmp(type, "sampler"))
			{
				mSamplerNames[slot] = baseName;
				mSamplerNamesArraySize[slot] = arraySize;
				if (arraySize > 1)
					for (int i = 0; i < arraySize; ++i)
						mSamplerNames[slot + i] = baseName + "[" + to_string(i) + "]";
			}
			else if (!strcmp(type, "sampler_c"))
			{
				mSamplerComparisonNames[slot] = baseName;
				mSamplerComparisonNamesArraySize[slot] = arraySize;
				if (arraySize > 1)
					for (int i = 0; i < arraySize; ++i)
						mSamplerComparisonNames[slot + i] = baseName + "[" + to_string(i) + "]";
			}
			else if (!strcmp(type, "texture") || !strcmp(type, "UAV"))
			{
				string element = resourceFormat(format);
				map<int, string> *mNames = &mTextureNames;
				map<int, int>    *mNamesArraySize = &mTextureNamesArraySize;
				map<int, string> *mType = &mTextureType;
				std::string rw;

				if (!strcmp(type, "UAV")) {
					mNames = &mUAVNames;
					mNamesArraySize = &mUAVNamesArraySize;
					mType = &mUAVType;
					rw = "RW";
				}

				(*mNames)[slot] = baseName;
				(*mNamesArraySize)[slot] = arraySize;
				if (arraySize > 1)
					for (int i = 0; i < arraySize; ++i)
						(*mNames)[slot + i] = baseName + "[" + to_string(i) + "]";
				if (!strcmp(dim, "1d"))
					(*mType)[slot] = rw + "Texture1D<" + element + ">";
				else if (!strcmp(dim, "1darray"))
					(*mType)[slot] = rw + "Texture1DArray<" + element + ">";
				else if(!strcmp(dim, "2d"))
					(*mType)[slot] = rw + "Texture2D<" + element + ">";
				else if (!strcmp(dim, "2darray"))
					(*mType)[slot] = rw + "Texture2DArray<" + element + ">";
				else if (!strcmp(dim, "3d"))
					(*mType)[slot] = rw + "Texture3D<" + element + ">";
				else if (!strcmp(dim, "cube"))
					(*mType)[slot] = rw + "TextureCube<" + element + ">";
				else if (!strcmp(dim, "cubearray"))
					(*mType)[slot] = rw + "TextureCubeArray<" + element + ">";
				else if (!strncmp(dim, "2dMS", 4) || !strncmp(dim, "2darrayMS", 9))
				{
					// The documentation says it's not legal, but we see Texture 2DMS with no ending size in WatchDogs. 
					// Instead of "2dMS4", it's just "2dMS". If we set that to Texture2DMS<float4>, with no size, 
					// it generates the same code as the ASM.	 sscanf returns -1 as an error.
					//
					// LogInfo("--> Texture %s: sprintf=%d as %s\n", dim, error, buffer);
					bool array = !strncmp(dim, "2darrayMS", 9);
					int samples = atoi(dim + (array ? 9 : 4));
					string texType = array ? "Texture2DMSArray" : "Texture2DMS";
					(*mType)[slot] = texType + "<" + element + (samples > 0 ? "," + to_string(samples) : "") + ">";
				}
				// Two new ones for Mordor.
				else if (!strcmp(dim, "buf"))
					(*mType)[slot] = rw + "Buffer<" + element + ">";
				else if (!strcmp(format, "struct"))
					(*mType)[slot] = rw + "StructuredBuffer<" + mStructuredBufferTypes[bindingName] + ">";
				else if (!strcmp(format, "byte"))
					(*mType)[slot] = rw + "ByteAddressBuffer";
				else
					logDecompileError("Unknown " + string(type) + " dimension: " + string(dim));
				for (int i = 1; i < arraySize; ++i)
					(*mType)[slot + i] = (*mType)[slot];
			}
			else if (!strcmp(type, "cbuffer"))
			{
				// A linker may give two different layouts the same name. Keep their slot bindings
				// from dcl_constantbuffer in that case, since reflection order is not binding order.
				mCBufferIdentifiers[slot] = baseName;
				auto inserted = mCBufferNames.emplace(name, cbArray ? -1 : slot);
				if (!inserted.second) inserted.first->second = -1;
			}
			NextLine(c, pos, size);
			// End?
			if (!strncmp(c + pos, "//\n", 3) || !strncmp(c + pos, "//\r", 3))
				break;
		}

		// The binding table omits globallycoherent and rasterizer ordered views (ROV).
		for (; !mUAVType.empty() && pos < size; NextLine(c, pos, size))
		{
			if (strncmp(c + pos, "dcl_uav_", 8))
				continue;
			string declaration(c + pos, strcspn(c + pos, "\r\n"));
			size_t reg = declaration.find(" u");
			if (reg == string::npos) reg = declaration.find(" U");
			if (reg == string::npos) continue;
			int slot = atoi(declaration.c_str() + reg + 2);
			auto it = mUAVType.find(slot);
			if (it == mUAVType.end()) continue;
			if (declaration.find("_rov") != string::npos && it->second.compare(0, 2, "RW") == 0)
				it->second = "RasterizerOrdered" + it->second.substr(2);
			if (declaration.find("_glc") != string::npos && it->second.compare(0, 17, "globallycoherent ") != 0)
				it->second = "globallycoherent " + it->second;
		}
	}

	// Some details missing from the binding table can be inferred from the instructions.
	void ResolveResourceTypes(Shader *shader)
	{
		vector<const Instruction*> allInsts;
		if (shader->eShaderType == HULL_SHADER)
		{
			for (uint32_t ph : { HS_CTRL_POINT_PHASE, HS_FORK_PHASE, HS_JOIN_PHASE })
				for (uint32_t instIdx = 0; instIdx < shader->asPhase[ph].ui32InstanceCount; ++instIdx)
					for (const Instruction &inst : shader->asPhase[ph].ppsInst[instIdx])
						allInsts.push_back(&inst);
		}
		else
		{
			for (const Instruction &inst : shader->asPhase[MAIN_PHASE].ppsInst[0])
				allInsts.push_back(&inst);
		}
		set<uint32_t> rawTgsmSlots;
		const auto &globalDecls = shader->asPhase[shader->eShaderType == HULL_SHADER ? HS_GLOBAL_DECL : MAIN_PHASE].ppsDecl[0];
		for (const Declaration &decl : globalDecls)
		{
			if (decl.eOpcode == OPCODE_DCL_THREAD_GROUP_SHARED_MEMORY_RAW && decl.ui32NumOperands >= 1)
				rawTgsmSlots.insert(decl.asOperands[0].ui32RegisterNumber);
		}
		map<uint32_t, array<int64_t, 4>> knownImm;
		auto clearKnownLanes = [&](const Operand &dst) {
			if (dst.eType != OPERAND_TYPE_TEMP) return;
			auto it = knownImm.find(dst.ui32RegisterNumber);
			if (it == knownImm.end()) return;
			const uint8_t m = destLaneMask(dst);
			for (int b = 0; b < 4; ++b)
				if (m & (1u << b)) it->second[b] = -1;
		};
		auto resolveAtomicByteOff = [&](const Operand &addr, bool isRaw) -> int64_t {
			if (addr.eType == OPERAND_TYPE_IMMEDIATE32)
			{
				const int lane = (isRaw || addr.iNumComponents == 1) ? 0 : 1;
				uint32_t bits = 0;
				memcpy(&bits, &addr.afImmediates[lane], sizeof(bits));
				return static_cast<int64_t>(bits);
			}
			if (addr.eType == OPERAND_TYPE_TEMP)
			{
				int lane = isRaw ? 0 : 1;
				if (addr.eSelMode == OPERAND_4_COMPONENT_SELECT_1_MODE)
					lane = static_cast<int>(addr.aui32Swizzle[0] & 3u);
				else if (addr.eSelMode == OPERAND_4_COMPONENT_SWIZZLE_MODE)
					lane = static_cast<int>(addr.aui32Swizzle[lane] & 3u);
				auto it = knownImm.find(addr.ui32RegisterNumber);
				if (it != knownImm.end() && it->second[lane] >= 0)
					return it->second[lane];
			}
			return -1;
		};
		map<uint32_t, bool> allStaticUavOffsets;
		map<uint32_t, bool> hasUavAtomic;
		map<uint32_t, bool> allStaticTgsmOffsets;
		map<uint32_t, bool> hasTgsmAtomic;
		for (const Instruction *pInst : allInsts)
		{
			const Instruction &inst = *pInst;
			const OPCODE_TYPE op = inst.eOpcode;
			if (op == OPCODE_IF || op == OPCODE_ELSE || op == OPCODE_ENDIF ||
				op == OPCODE_LOOP || op == OPCODE_ENDLOOP ||
				op == OPCODE_SWITCH || op == OPCODE_CASE || op == OPCODE_DEFAULT || op == OPCODE_ENDSWITCH ||
				op == OPCODE_LABEL || op == OPCODE_CALL || op == OPCODE_CALLC || op == OPCODE_INTERFACE_CALL)
			{
				knownImm.clear();
				continue;
			}
			const bool immediate = inst.eOpcode >= OPCODE_IMM_ATOMIC_IADD && inst.eOpcode <= OPCODE_IMM_ATOMIC_UMIN;
			const bool atomic = immediate || (inst.eOpcode >= OPCODE_ATOMIC_AND && inst.eOpcode <= OPCODE_ATOMIC_UMIN);
			if (atomic)
			{
				const int first = immediate ? 1 : 0;
				const Operand &target = inst.asOperands[first];
				const Operand &addr = inst.asOperands[first + 1];
				const bool isSignedOp = inst.eOpcode == OPCODE_ATOMIC_IMAX || inst.eOpcode == OPCODE_ATOMIC_IMIN ||
					inst.eOpcode == OPCODE_IMM_ATOMIC_IMAX || inst.eOpcode == OPCODE_IMM_ATOMIC_IMIN;
				const bool isUnsignedOp = inst.eOpcode == OPCODE_ATOMIC_UMAX || inst.eOpcode == OPCODE_ATOMIC_UMIN ||
					inst.eOpcode == OPCODE_IMM_ATOMIC_UMAX || inst.eOpcode == OPCODE_IMM_ATOMIC_UMIN;
				if (target.eType == OPERAND_TYPE_UNORDERED_ACCESS_VIEW)
				{
					const uint32_t slot = target.ui32RegisterNumber;
					hasUavAtomic[slot] = true;
					if (!allStaticUavOffsets.count(slot)) allStaticUavOffsets[slot] = true;
					const int64_t byteOff = resolveAtomicByteOff(addr, false);
					if (byteOff >= 0)
					{
						mResolvedAtomicByteOff[&inst] = static_cast<uint32_t>(byteOff);
						const uint32_t wordOff = static_cast<uint32_t>(byteOff) / 4u;
						if (isSignedOp) { mSignedAtomicUAVs.insert(slot); mSignedAtomicWordOffsets[slot].insert(wordOff); }
						else if (isUnsignedOp) { mUnsignedAtomicWordOffsets[slot].insert(wordOff); }
					}
					else
					{
						allStaticUavOffsets[slot] = false;
						if (isSignedOp) mSignedAtomicUAVs.insert(slot);
					}
				}
				else if (target.eType == OPERAND_TYPE_THREAD_GROUP_SHARED_MEMORY)
				{
					const uint32_t slot = target.ui32RegisterNumber;
					hasTgsmAtomic[slot] = true;
					if (!allStaticTgsmOffsets.count(slot)) allStaticTgsmOffsets[slot] = true;
					const bool isRaw = rawTgsmSlots.count(slot) != 0;
					const int64_t byteOff = resolveAtomicByteOff(addr, isRaw);
					if (byteOff >= 0)
					{
						mResolvedAtomicByteOff[&inst] = static_cast<uint32_t>(byteOff);
						const uint32_t wordOff = static_cast<uint32_t>(byteOff) / 4u;
						if (isSignedOp) { mSignedAtomicTGSM.insert(slot); mSignedAtomicTGSMWordOffsets[slot].insert(wordOff); }
						else if (isUnsignedOp) { mUnsignedAtomicTGSMWordOffsets[slot].insert(wordOff); }
					}
					else
					{
						allStaticTgsmOffsets[slot] = false;
						if (isSignedOp) mSignedAtomicTGSM.insert(slot);
					}
				}
			}
			else if (inst.eOpcode == OPCODE_LD_STRUCTURED || inst.eOpcode == OPCODE_STORE_STRUCTURED)
			{
				const Operand &target = inst.asOperands[inst.eOpcode == OPCODE_LD_STRUCTURED ? 3 : 0];
				if (target.eType == OPERAND_TYPE_UNORDERED_ACCESS_VIEW && inst.asOperands[2].eType != OPERAND_TYPE_IMMEDIATE32)
					allStaticUavOffsets[target.ui32RegisterNumber] = false;
				else if (target.eType == OPERAND_TYPE_THREAD_GROUP_SHARED_MEMORY && inst.asOperands[2].eType != OPERAND_TYPE_IMMEDIATE32)
					allStaticTgsmOffsets[target.ui32RegisterNumber] = false;
			}
			else if (inst.eOpcode == OPCODE_LD_RAW || inst.eOpcode == OPCODE_STORE_RAW)
			{
				const Operand &target = inst.asOperands[inst.eOpcode == OPCODE_LD_RAW ? 2 : 0];
				if (target.eType == OPERAND_TYPE_THREAD_GROUP_SHARED_MEMORY && inst.asOperands[1].eType != OPERAND_TYPE_IMMEDIATE32)
					allStaticTgsmOffsets[target.ui32RegisterNumber] = false;
			}
			if (op == OPCODE_MOV && !inst.bSaturate && inst.ui32NumOperands >= 2 && inst.asOperands[0].eType == OPERAND_TYPE_TEMP)
			{
				const Operand &dst = inst.asOperands[0];
				const Operand &src = inst.asOperands[1];
				auto &entry = knownImm[dst.ui32RegisterNumber];
				if (entry[0] == 0 && entry[1] == 0 && entry[2] == 0 && entry[3] == 0)
					entry = { -1, -1, -1, -1 };
				const uint8_t m = destLaneMask(dst);
				if (src.eType == OPERAND_TYPE_IMMEDIATE32)
				{
					for (int b = 0; b < 4; ++b)
					{
						if (!(m & (1u << b))) continue;
						int srcLane = 0;
						if (src.iNumComponents > 1)
						{
							if (src.eSelMode == OPERAND_4_COMPONENT_SELECT_1_MODE)
								srcLane = static_cast<int>(src.aui32Swizzle[0] & 3u);
							else if (src.eSelMode == OPERAND_4_COMPONENT_SWIZZLE_MODE)
								srcLane = static_cast<int>(src.aui32Swizzle[b] & 3u);
							else
								srcLane = b;
						}
						uint32_t bits = 0;
						memcpy(&bits, &src.afImmediates[srcLane], sizeof(bits));
						entry[b] = static_cast<int64_t>(bits);
					}
				}
				else
				{
					for (int b = 0; b < 4; ++b)
						if (m & (1u << b)) entry[b] = -1;
				}
			}
			else if (!isNonWritingOpcode(op) && inst.ui32NumOperands >= 1)
			{
				const uint32_t firstSrc = isTwoDestOpcode(op) ? 2u : 1u;
				for (uint32_t d = 0; d < firstSrc && d < inst.ui32NumOperands; ++d)
					clearKnownLanes(inst.asOperands[d]);
			}
		}
		// Helper: can every atomic & structured access on a reflected UAV resolve directly to a struct member?
		auto canKeepReflectedStruct = [&](uint32_t slot) -> bool {
			if (!allStaticUavOffsets.count(slot) || !allStaticUavOffsets[slot]) return false;
			if (!shader->sInfo->aui32ResourceMap[RGROUP_UAV].count(slot)) return false;
			ConstantBuffer *layout = nullptr;
			GetConstantBufferFromBindingPoint(RGROUP_UAV, slot, shader->sInfo, &layout);
			if (!layout || layout->asVars.empty())
				return false;
			for (const Instruction *pInst : allInsts)
			{
				const Instruction &inst = *pInst;
				const bool immediate = inst.eOpcode >= OPCODE_IMM_ATOMIC_IADD && inst.eOpcode <= OPCODE_IMM_ATOMIC_UMIN;
				const bool atomic = immediate || (inst.eOpcode >= OPCODE_ATOMIC_AND && inst.eOpcode <= OPCODE_ATOMIC_UMIN);
				if (!atomic) continue;
				const int first = immediate ? 1 : 0;
				const Operand &target = inst.asOperands[first];
				if (target.eType != OPERAND_TYPE_UNORDERED_ACCESS_VIEW || target.ui32RegisterNumber != slot) continue;
				auto offIt = mResolvedAtomicByteOff.find(&inst);
				if (offIt == mResolvedAtomicByteOff.end()) return false;
				uint32_t byteOff = offIt->second;
				ShaderVarType *var = &layout->asVars[0].sType;
				uint32_t swiz = (byteOff % 16) / 4;
				int32_t index = -1, rebase = -1;
				if (var->Class == SVC_STRUCT && !GetShaderVarFromOffset(byteOff / 16, &swiz, layout, &var, &index, &rebase))
					return false;
				if (var->Type != SVT_INT && var->Type != SVT_UINT)
					return false;
			}
			return true;
		};
		for (const auto &kv : hasUavAtomic)
		{
			const uint32_t slot = kv.first;
			if (allStaticUavOffsets[slot] && !mSignedAtomicWordOffsets[slot].empty() && !mUnsignedAtomicWordOffsets[slot].empty())
				mPerFieldWordUAVs.insert(slot);
		}
		for (const auto &kv : hasTgsmAtomic)
		{
			const uint32_t slot = kv.first;
			if (allStaticTgsmOffsets[slot] && !mSignedAtomicTGSMWordOffsets[slot].empty() && !mUnsignedAtomicTGSMWordOffsets[slot].empty())
				mPerFieldWordTGSM.insert(slot);
		}
		for (const Instruction *pInst : allInsts)
		{
			const Instruction &inst = *pInst;
			const bool immediate = inst.eOpcode >= OPCODE_IMM_ATOMIC_IADD && inst.eOpcode <= OPCODE_IMM_ATOMIC_UMIN;
			const bool atomic = immediate || (inst.eOpcode >= OPCODE_ATOMIC_AND && inst.eOpcode <= OPCODE_ATOMIC_UMIN);
			if (inst.eOpcode == OPCODE_LD || inst.eOpcode == OPCODE_LD_MS || inst.eOpcode == OPCODE_SAMPLE ||
				inst.eOpcode == OPCODE_SAMPLE_L || inst.eOpcode == OPCODE_SAMPLE_B || inst.eOpcode == OPCODE_SAMPLE_D)
			{
				// SM4 can load .xyzw from a scalar declaration and consume only .x later.
				const Operand &src = inst.asOperands[2];
				int slot = src.ui32RegisterNumber;
				if (mTextureNames.count(slot) && !mTextureNamesArraySize.count(slot))
					while (slot > 0 && !mTextureNamesArraySize.count(slot)) --slot;
				auto it = mTextureType.find(slot);
				if (it == mTextureType.end()) continue;
				string &type = it->second;
				int width = textureElementWidth(type);
				for (int lane = 0; lane < 4; ++lane)
				{
					if (!(inst.asOperands[0].ui32CompMask & (1 << lane)) || src.aui32Swizzle[lane] < width) continue;
					size_t end = type.find_first_of(",>");
					if (end != string::npos)
					{
						if (isdigit(type[end - 1])) type[end - 1] = '4';
						else type.insert(end, "4");
						for (int index = 1; index < mTextureNamesArraySize[slot]; ++index)
							mTextureType[slot + index] = type;
					}
					break;
				}
			}

			if (!atomic && inst.eOpcode != OPCODE_LD_STRUCTURED && inst.eOpcode != OPCODE_STORE_STRUCTURED)
				continue;
			const Operand &target = inst.asOperands[inst.eOpcode == OPCODE_LD_STRUCTURED ? 3 : immediate ? 1 : 0];
			bool uav = target.eType == OPERAND_TYPE_UNORDERED_ACCESS_VIEW;
			if (!uav && target.eType != OPERAND_TYPE_RESOURCE) continue;
			uint32_t slot = target.ui32RegisterNumber;
			// Typed interlocked operations require a scalar UAV even with stripped reflection.
			if (atomic)
			{
				mAtomicUAVs.insert(slot);
				if (uav && canKeepReflectedStruct(slot)) continue;
			}
			else if (inst.asOperands[2].eType == OPERAND_TYPE_IMMEDIATE32) continue;

			// A runtime byte address can cross member boundaries. Use the same word array
			// as stripped structured buffers, retaining the reflected stride and binding.
			ResourceGroup group = uav ? RGROUP_UAV : RGROUP_TEXTURE;
			auto &types = uav ? mUAVType : mTextureType;
			auto type = types.find(slot);
			if (type == types.end() || type->second.find("StructuredBuffer<") == string::npos || integerTexture(type->second)) continue;
			if (!shader->sInfo->aui32ResourceMap[group].count(slot)) continue;
			if (!mWordBuffers.emplace(group, slot).second) continue;
			ConstantBuffer *layout = nullptr;
			GetConstantBufferFromBindingPoint(group, slot, shader->sInfo, &layout);
			if (!layout || !layout->ui32TotalSizeInBytes) throw runtime_error("Missing structured buffer stride");
			string name = (uav ? mUAVNames : mTextureNames).at(slot);
			string def;
			if (uav && mPerFieldWordUAVs.count(slot))
			{
				const auto &sOffs = mSignedAtomicWordOffsets[slot];
				def = "struct " + name + "_t {\n";
				const uint32_t words = layout->ui32TotalSizeInBytes / 4;
				for (uint32_t w = 0; w < words; ++w)
					def += "  " + string(sOffs.count(w) ? "int" : "uint") + " f" + to_string(w) + ";\n";
				def += "};\n";
			}
			else
			{
				const char *wordType = (uav && mSignedAtomicUAVs.count(slot)) ? "int" : "uint";
				def = "struct " + name + "_t { " + wordType + " val[" + to_string(layout->ui32TotalSizeInBytes / 4) + "]; };\n";
			}
			mOutput.insert(mOutput.end(), def.begin(), def.end());
			type->second.replace(type->second.find('<'), string::npos, "<" + name + "_t>");
		}
	}

	void WriteResourceDefinitions()
	{
		char buffer[1024];
		_snprintf_s(buffer, 256, 256, "\n");
		mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));

		for (map<int, string>::iterator i = mSamplerNames.begin(); i != mSamplerNames.end(); ++i)
		{
			if (mSamplerNamesArraySize[i->first] == 1)
			{
				sprintf(buffer, "SamplerState %s : register(s%d);\n", i->second.c_str(), i->first);
				/*
				sprintf(buffer, "SamplerState %s : register(s%d)\n"
				"{\n"
				"  AddressU = wrap;\n"
				"  AddressV = wrap;\n"
				"  AddressW = clamp;\n"
				"  BorderColor = 1;\n"
				"  MinLOD = 0;\n"
				"  MaxLOD = 0;\n"
				"  MipLODBias = -100;\n"
				"};\n", i->second.c_str(), i->first+5);
				*/
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
			else if (mSamplerNamesArraySize[i->first] > 1)
			{
				string baseName = i->second.substr(0, i->second.find('['));
				sprintf(buffer, "SamplerState %s[%d] : register(s%d);\n", baseName.c_str(), mSamplerNamesArraySize[i->first], i->first);
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
		}
		for (map<int, string>::iterator i = mSamplerComparisonNames.begin(); i != mSamplerComparisonNames.end(); ++i)
		{
			if (mSamplerComparisonNamesArraySize[i->first] == 1)
			{
				sprintf(buffer, "SamplerComparisonState %s : register(s%d);\n", i->second.c_str(), i->first);
				/*
				sprintf(buffer, "SamplerComparisonState %s : register(s%d)\n"
				"{\n"
				"  AddressU = wrap;\n"
				"  AddressV = wrap;\n"
				"  AddressW = clamp;\n"
				"  BorderColor = 1;\n"
				"  MinLOD = 0;\n"
				"  MaxLOD = 0;\n"
				"  MipLODBias = -100;\n"
				"};\n", i->second.c_str(), i->first+5);
				*/
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
			else if (mSamplerComparisonNamesArraySize[i->first] > 1)
			{
				string baseName = i->second.substr(0, i->second.find('['));
				sprintf(buffer, "SamplerComparisonState %s[%d] : register(s%d);\n", baseName.c_str(), mSamplerComparisonNamesArraySize[i->first], i->first);
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
		}
		for (map<int, string>::iterator i = mTextureNames.begin(); i != mTextureNames.end(); ++i)
		{
			if (mTextureNamesArraySize[i->first] == 1)
			{
				sprintf(buffer, "%s %s : register(t%d);\n", mTextureType[i->first].c_str(), i->second.c_str(), i->first);
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
			else if (mTextureNamesArraySize[i->first] > 1)
			{
				string baseName = i->second.substr(0, i->second.find('['));
				sprintf(buffer, "%s %s[%d] : register(t%d);\n", mTextureType[i->first].c_str(), baseName.c_str(), mTextureNamesArraySize[i->first], i->first);
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
		}
		for (map<int, string>::iterator i = mUAVNames.begin(); i != mUAVNames.end(); ++i)
		{
			if (mUAVNamesArraySize[i->first] == 1)
			{
				sprintf(buffer, "%s %s : register(u%d);\n", mUAVType[i->first].c_str(), i->second.c_str(), i->first);
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
			else if (mUAVNamesArraySize[i->first] > 1)
			{
				string baseName = i->second.substr(0, i->second.find('['));
				sprintf(buffer, "%s %s[%d] : register(u%d);\n", mUAVType[i->first].c_str(), baseName.c_str(), mUAVNamesArraySize[i->first], i->first);
				mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
		}
	}

	// The disassembler reports offsets in bytes and sizes without trailing padding.
	// Matrix and array strides, on the other hand, are whole 16-byte registers.
	static void GetBufferLayout(BufferEntry &e, const char *type)
	{
		e.boolean = !strncmp(type, "bool", 4);
		e.isDouble = !strncmp(type, "double", 6);
		e.signedInteger = !strncmp(type, "int", 3);
		e.integer = e.signedInteger || !strncmp(type, "uint", 4) || !strcmp(type, "dword");
		const char *x = strchr(type, 'x');
		e.matrix = x != nullptr;
		if (x)
		{
			int rows = x[-1] - '0';
			int columns = x[1] - '0';
			e.vectors = e.isRowMajor ? rows : columns;
			e.components = e.isRowMajor ? columns : rows;
		}
		else
		{
			char last = type[strlen(type) - 1];
			e.components = last >= '1' && last <= '4' ? last - '0' : 1;
		}
		if (e.isDouble && !e.matrix)
		{
			e.doubleElems = e.components;
			if (e.doubleElems > 2)
			{
				e.vectors = 2;
				e.components = 4;
			}
			else
			{
				e.components = e.doubleElems * 2;
			}
		}
	}

	static string BufferField(const BufferEntry &e, const string &swizzle, string index)
	{
		// Start fresh with original string and just replace, not char* manipulate.
		// base e.g: g_OmniLights[0].m_PositionFar
		string base = e.Name;
		if (!index.empty())
		{
			// We can't use the old non-multiplied index variable if it was the same one overwritten with the result of the multiplication. TestShaders/GameExamples/DOAXVV/ba2ad61fa36ff709-vs.bin
			// Most common case, like: g_AmbientCube[r3.w] and Globals[r19.w+63]
			// Bug was to not handle the struct case here, and truncate string.
			//  Like g_OmniLights[r5.w].m_PositionFar -> g_OmniLights[r5.w]
			//sprintf(right3 + strlen(right3), "[%s]", indexRegister);
			// Another bug was to miss array indexing into a variable name. So if i->second.Name
			// is not a zero index element, we need to preserve the offset.
			// Like a JC3 variant of cb0[r19.w + 63].xyzw becoming Globals[r19.w+63]
			// Normally an offset turns into an actual named variable.
			// Convert the fixed part of the register address to an offset from this array.
			int offset = e.matrixRow;
			size_t pos = 0;
			for (int stride : e.strides)
			{
				pos = base.find('[', pos) + 1;
				offset += atoi(base.c_str() + pos) * stride;
			}
			if (offset)
				index = "(" + index + " + " + to_string(offset) + ")";

			// TODO: Emit dynamically indexed matrix arrays as float4 registers in storage order so FXC can avoid udiv
			// for the element and remainder (e.g. BoneMatrices[i / 3][i % 3]). Keep the name and comment the original
			// matrix type and dimensions. Leave statically indexed arrays as matrices.
			// Keep the offset signed until the base is added. Once inside the array,
			// strides divide nonnegative indices, avoiding signed division emulation.
			if (!e.strides.empty() && e.strides.front() > 1)
				index = "uint(" + index + ")";

			// Remove existing index.
			// e.g. cb0[r21.y + 55] -> PointLight[r21.y]
			// leave it named with register and bufOffset, e.g. cb0[r19.w + 63] -> Globals[r19.w+63]
			pos = 0;
			for (int stride : e.strides)
			{
				pos = base.find('[', pos) + 1;
				size_t end = base.find(']', pos);
				string element = stride == 1 ? index : index + " / " + to_string(stride);
				base.replace(pos, end - pos, element);
				pos += element.size();
				index = "(" + index + " % " + to_string(stride) + ")";
			}
		}

		if (e.isDouble)
		{
			if (e.doubleElems <= 1)
				return "asfloat(_d2u(" + base + ")." + swizzle + ")";
			if (e.matrixRow == 0)
				return "asfloat(uint4(_d2u(" + base + ".x), _d2u(" + base + ".y))." + swizzle + ")";
			if (e.doubleElems == 3)
				return "asfloat(_d2u(" + base + ".z)." + swizzle + ")";
			return "asfloat(uint4(_d2u(" + base + ".z), _d2u(" + base + ".w))." + swizzle + ")";
		}
		if (e.matrix && index.empty())
		{
			base += ".";
			for (char component : swizzle)
			{
				char vectorIndex = '0' + e.matrixRow;
				char lane = component == 'w' ? '3' : '0' + component - 'x';
				base += "_m";
				base += e.isRowMajor ? vectorIndex : lane;
				base += e.isRowMajor ? lane : vectorIndex;
			}
		}
		else
		{
			if (e.matrix)
			{
				// HLSL indexes rows. A relative DXBC offset selects a stored vector.
				if (!e.isRowMajor)
					base = "transpose(" + base + ")";
				base += "[" + index + "]";
			}
			if (e.components > 1 || swizzle.size() > 1)
				base += "." + swizzle;
		}
		if (e.boolean)
		{
			string width = swizzle.size() == 1 ? "" : to_string(swizzle.size());
			return "asfloat(-int" + width + "(" + base + "))";
		}
		return e.integer ? "asfloat(" + base + ")" : base;
	}

	void ResolveBufferOperand(char *operand)
	{
		string source = operand;
		size_t open = source.find('[');
		size_t close = source.rfind(']');
		if (open == string::npos || close == string::npos || close <= open + 1 || source[close + 1] != '.')
		{
			logDecompileError("Invalid constant buffer operand: " + source);
			return;
		}
		string address = source.substr(open + 1, close - open - 1);
		string mask = source.substr(close + 2);
		if (source.compare(0, 3, "cb[") == 0)
		{
			size_t split = address.find("][");
			if (split == string::npos)
			{
				logDecompileError("Invalid dynamic interface constant buffer operand: " + source);
				return;
			}
			string offExpr = address.substr(split + 2);
			int offset = 0;
			string idx;
			char regAndSwiz[opcodeSize];
			if (sscanf_s(offExpr.c_str(), "%d", &offset) == 1)
			{
				idx = to_string(offset);
			}
			else if (sscanf_s(offExpr.c_str(), "%[^+]+%d", regAndSwiz, UCOUNTOF(regAndSwiz), &offset) >= 1)
			{
				idx = "asint(" + string(regAndSwiz) + ")" + (offset ? " + " + to_string(offset) : "");
			}
			else
			{
				logDecompileError("Invalid dynamic interface constant buffer offset: " + source);
				return;
			}
			if (mInFuncBody)
				mFuncBodyMaxThisCb[mCurrentFbId] = max(mFuncBodyMaxThisCb[mCurrentFbId], offset + 1);
			string value = "_this_cb[" + idx + "]." + mask;
			if (value.size() >= opcodeSize) throw runtime_error("Cbuffer expression too long");
			strcpy_s(operand, opcodeSize, value.c_str());
			return;
		}
		int slot = -1;
		if (source[0] != 'i' && (sscanf_s(operand, "cb%d", &slot) != 1 || slot < 0 || slot > 15))
		{
			logDecompileError("Invalid constant buffer slot: " + source);
			return;
		}

		if (model51 && slot >= 0 && ranges.at("b" + to_string(slot)).array())
		{
			size_t split = address.find("][");
			if (split == string::npos) throw runtime_error("Missing cbuffer descriptor index");
			string row = RangeIndex(address.substr(split + 2), 0, false);
			string value = CBufferIdentifier(slot) + "[" + address.substr(0, split) + "].data[" + row + "]." + mask;
			if (value.size() >= opcodeSize) throw runtime_error("Cbuffer expression too long");
			strcpy_s(operand, opcodeSize, value.c_str());
			return;
		}

		// By scanning these in this order, we are sure to cover every variant, without mismatches.
		// We use the unusual format of [^+] for the string lookup because ReadStatement has already
		// crushed the spaces out of the input.
		// Like: -cb2[r12.w+63].xyzx  as : -cb(bufIndex)[(regAndSwiz)+(bufOffset)]
		// Like: cb1[29].xyzx  Most common variant.  If a register, %d will fail.
		// Like: cb0[r0.w].xy
		// Like: icb[r0.w+0].xyzw
		int offset = 0;
		string index;
		char regAndSwiz[opcodeSize];
		if (sscanf_s(address.c_str(), "%d", &offset) != 1)
		{
			if (sscanf_s(address.c_str(), "%[^+]+%d", regAndSwiz, UCOUNTOF(regAndSwiz), &offset) < 1)
			{
				logDecompileError("Invalid constant buffer index: " + source);
				return;
			}
			index = "asint(" + string(regAndSwiz) + ")";
		}
		if (offset < 0 || offset >= 4096)
		{
			logDecompileError("Constant buffer offset out of range: " + source);
			return;
		}

		// -1 is used as 'index' for icb entries.
		// Like: icb[22].w  doesn't seem to exist, but here for completeness.
		// -1 is used as 'index' for icb entries.
		// Like: icb[r1.z].xy
		// -1 is used as 'index' for icb entries.
		// Missing mCBufferData name for this buffer entry.  In the icb case, that's
		// expected, because entries are not named. Just build the CBufferData to use.
		// Bit of a hack workaround, but icb doesn't really fit here.
		// output will be like: icb[r6.z + 10]
		string expression;
		if (slot == -1)
		{
			if (index.empty())
				index = to_string(offset);
			else if (offset)
				index += " + " + to_string(offset);
			expression = "icb[" + index + "]." + mask;
			if (mIntegerICB) expression = "asfloatbits(" + expression + ")";
		}
		else
		{
			// Some constant buffers no longer have variable names, giving us generic names like cb0[23].
			// The syntax doesn't work to use those names, so in this scenario, we want to just use the strPos name, unchanged.
			// mCBufferData includes the actual named variable, as the way to convert numeric offsets
			// back into proper names.  -cb2[r12.w + 63].xyzx -> _SpotLightDirection[r12.w].xyz
			// We are already there
			// A single swizzle can span several declarations packed into the same register.
			int key = (slot << 16) + offset * 16;
			const BufferEntry *field = nullptr;
			string swizzle;
			for (char lane : mask)
			{
				const char *channels = "xyzw";
				const char *component = strchr(channels, lane);
				if (!component)
				{
					logDecompileError("Invalid constant buffer swizzle: " + source);
					return;
				}
				int byte = key + int(component - channels) * 4;
				auto it = mCBufferData.upper_bound(byte);
				if (it == mCBufferData.begin() || (--it)->first < key || byte >= it->first + it->second.components * 4)
				{
					//error parsing shader> 3 Error parsing buffer offset : icb[r6.z + 10].w
					//bufIndex : -1  bufOffset : 10
					//strPos : +10].w
					logDecompileError("Missing constant buffer field: " + source);
					return;
				}
				if (field && field != &it->second)
				{
					expression += BufferField(*field, swizzle, index) + ", ";
					swizzle.clear();
				}
				field = &it->second;
				swizzle += channels[(byte - it->first) / 4];
			}
			if (!field)
			{
				logDecompileError("Missing constant buffer swizzle: " + source);
				return;
			}
			string lastField = BufferField(*field, swizzle, index);
			expression = expression.empty() ? lastField : "float" + to_string(mask.size()) + "(" + expression + lastField + ")";
		}
		if (expression.size() >= opcodeSize)
		{
			logDecompileError("Constant buffer expression too long: " + source);
			return;
		}
		strcpy_s(operand, opcodeSize, expression.c_str());
	}

	string BufferInitializer(const char *c, size_t &pos, size_t size, int key)
	{
		const char *defaultid = "//      = ";
		// No default value.
		if (pos >= size || strncmp(c + pos, defaultid, strlen(defaultid)))
			return "";

		// Earlier restrictions on initializers. All shapes below use the same packed register layout.
		// No idea what an assignment to a bool4 would look like in ASM, so let's just log if we see
		// this, and fix it later.
		// Only 4x4 for now, not sure this is all working, so going with known needed case.
		// If we don't know what the initializer is, let's not just keep reading through it.  Let's now scan
		// them and output them, with a bad line in between for hand-fixing.  But, the shader will be generated.
		// Loop through any remaining constant declarations to output
		vector<unsigned> values;
		do
		{
			unsigned words[4];
			int count = sscanf_s(c + pos, "//%*[ =]0x%x 0x%x 0x%x 0x%x", words, words + 1, words + 2, words + 3);
			if (count <= 0)
				break;
			values.insert(values.end(), words, words + count);
			NextLine(c, pos, size);
		} while (pos < size && !strncmp(c + pos, "//        0x", 12));

		string result;
		for (auto it = mCBufferData.lower_bound(key); it != mCBufferData.end(); ++it)
		{
			const BufferEntry &e = it->second;
			size_t start = (it->first - key) / 4;
			if (start >= values.size())
				break;
			if (e.matrixRow)
				continue;
			if (values.size() < start + (e.vectors - 1) * 4 + e.components)
			{
				logDecompileError("Incomplete constant buffer initializer: " + e.Name);
				return "";
			}

			// Initializers are written row by row, including for column-major matrices.
			const int rows = e.isRowMajor ? e.vectors : e.components;
			const int columns = e.isRowMajor ? e.components : e.vectors;
			for (int i = 0; i < rows * columns; ++i)
			{
				int row = i / columns;
				int col = i % columns;
				unsigned word = values[start + (e.isRowMajor ? row * 4 + col : col * 4 + row)];
				if (!result.empty())
					result += ", ";
				// For bool values, the usual conversion by %e creates QNAN, so handle them specifically. (e.g. = 0xffffffff)
				if (e.boolean)
					result += word ? "true" : "false";
				// Special int case, to avoid converting to float badly, creating #QNAN instead.
				else if (e.integer)
					result += e.signedInteger ? to_string(int(word)) : to_string(word) + "u";
				else
				{
					float value;
					memcpy(&value, &word, sizeof(value));
					char literal[64];
					sprintf_s(literal, "%.9g", value);
					result += literal;
					if (!strpbrk(literal, ".eE"))
						result += ".0";
				}
			}
		}
		return " = {" + result + "}";
	}

	static string BufferMemberName(const string &name, int slot, bool inStruct)
	{
		// A generated register can silently shadow a reflected global of the same name.
		// The cmp macro also expands after a struct member access.
		string id = name.substr(0, name.find('['));
		bool reg = id.size() > 1 && strchr("rvox", id[0]) && id.find_first_not_of("0123456789", 1) == string::npos;
		if (id == "cmp" || (!inStruct && (reg || id == "icb" || id == "bitmask" || id == "uiDest" || id == "fDest")))
			return "cb" + to_string(slot) + "_" + name;
		return name;
	}

	void ParseBufferDefinitions(Shader *shader, const char *c, size_t size)
	{
		mUsesProjection = false;
		mCBufferData.clear();
		// Immediate buffer.
		// icb reads already contain the array name. Only reflected fields need a lookup.
		vector<vector<int>> pendingStructAttributes;
		int structLevel = -1;
		// Search for buffer.
		const char *headerid = "// cbuffer ";
		size_t pos = 0;
		while (pos + strlen(headerid) <= size)
		{
			// Read next buffer.
			while (pos + strlen(headerid) <= size)
			{
				if (!strncmp(c + pos, headerid, strlen(headerid)))
					break;
				else
				{
					NextLine(c, pos, size);
				}
			}
			if (pos + strlen(headerid) > size) return;
			char name[256];
			int numRead = sscanf_s(c + pos, "// cbuffer %s", name, UCOUNTOF(name));
			if (numRead != 1)
			{
				logDecompileError("Error parsing buffer name: " + string(c + pos, min(size - pos, size_t(80))));
				return;
			}
			NextLine(c, pos, size);
			NextLine(c, pos, size);
			// Map buffer name to register.
			map<string, int>::iterator i = mCBufferNames.find(name);
			if (i == mCBufferNames.end())
			{
				logDecompileError("Buffer not found in resource declaration: " + string(name));
				return;
			}
			const int bufferRegister = i->second;
			if (bufferRegister == -1) continue;
			// Write declaration.
			char buffer[1024];
			sprintf_s(buffer, "\ncbuffer %s : register(b%d)\n{\n", CBufferIdentifier(bufferRegister).c_str(), bufferRegister);
			mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			do
			{
				const char *eolPos = strchr(c + pos, '\n');
				if (!eolPos || eolPos - c - pos + 1 >= sizeof(buffer))
				{
					logDecompileError("Invalid constant buffer declaration");
					return;
				}
				memcpy(buffer, c + pos, eolPos - c - pos + 1);
				buffer[eolPos - c - pos + 1] = 0;
				// Skip opening bracket.
				if (strstr(buffer, " {\n") || strstr(buffer, " {\r\n"))
				{
					NextLine(c, pos, size);
					continue;
				}
				// Ignore empty line.
				if (buffer[0] == '/' && buffer[1] == '/')
				{
					int ePos = 2;
					while (buffer[ePos] != 0 && (buffer[ePos] == ' ' || buffer[ePos] == '\t' || buffer[ePos] == '\n' || buffer[ePos] == '\r')) ++ePos;
					if (!buffer[ePos])
					{
						NextLine(c, pos, size);
						continue;
					}
				}
				// Struct definition?
				//if (strstr(buffer, " struct\n") || strstr(buffer, " struct "))
				if (strstr(buffer, " struct\n") || strstr(buffer, " struct ") || strstr(buffer, "//   struct\r\n")) //dx9
				{
					pendingStructAttributes.emplace_back();
					++structLevel;
					mOutput.insert(mOutput.end(), '\n');
					for (int i = -1; i < structLevel; ++i)
					{
						mOutput.insert(mOutput.end(), ' '); mOutput.insert(mOutput.end(), ' ');
					}
					const char *structHeader = strstr(buffer, "struct");
					// Can't use structure declaration: If we use the structure name, it has to be copied on top.
					//if (structLevel)
					structHeader = "struct\n";
					mOutput.insert(mOutput.end(), structHeader, structHeader + strlen(structHeader));
					for (int i = -1; i < structLevel; ++i)
					{
						mOutput.push_back(' '); mOutput.push_back(' ');
					}
					const char *structHeader2 = "{\n";
					mOutput.insert(mOutput.end(), structHeader2, structHeader2 + strlen(structHeader2));
					//skip struct's next line"//   {\r\n" //dx9 (Was there a point to this commented out line? -DSS)
					NextLine(c, pos, size);
					continue;
				}
				if (strstr(buffer, " }"))
				{
					// Read struct name.
					const char *start = strchr(c + pos, '}');
					const char *end = strchr(start, ';');
					if (!end || end >= eolPos || end - start < 3)
					{
						logDecompileError("Invalid constant buffer struct name");
						return;
					}
					string instance = BufferMemberName(string(start + 2, end), bufferRegister, structLevel > 0);
					string structName = instance + ".";
					// Read offset.
					pos = end - c;
					while (pos < size && c[pos] != '/') pos++;
					int offset = 0;
					numRead = sscanf_s(c + pos, "// Offset: %d", &offset);
					if (numRead != 1 || offset < 0 || offset >= 65536)
					{
						logDecompileError("6 Error parsing buffer offset: " + string(c + pos, min(size - pos, size_t(80))));
						return;
					}
					// Prefix struct attributes.
					if (structLevel < 0) {
						logDecompileError("structLevel is negative - malformed shader?\n");
						return;
					}
					const auto &members = pendingStructAttributes.back();
					size_t arrayPos = structName.find('[');
					int arraySize = 1;
					if (arrayPos != string::npos)
					{
						if (sscanf_s(structName.c_str() + arrayPos + 1, "%d", &arraySize) != 1 || arraySize < 1)
						{
							logDecompileError("Error parsing struct array size: " + structName);
							return;
						}
						structName.resize(arrayPos);
					}
					// Calculate struct size.
					// Members may share a register or leave a gap. Count up to the last occupied register.
					int startKey = (bufferRegister << 16) + offset;
					int structSize = members.empty() ? 0 : ((*max_element(members.begin(), members.end()) - startKey) / 16 + 1) * 16;
					if (structSize <= 0 || arraySize > (65536 - offset) / structSize)
					{
						logDecompileError("Invalid constant buffer struct size: " + structName);
						return;
					}
					for (int i = arraySize - 1; i >= 0; --i)
					{
						string prefix = arrayPos == string::npos ? structName : structName + "[" + to_string(i) + "].";
						for (int key : members)
						{
							BufferEntry member = mCBufferData.at(key);
							member.Name = prefix + member.Name;
							if (arrayPos != string::npos)
								member.strides.insert(member.strides.begin(), structSize / 16);
							int dest = key + i * structSize;
							mCBufferData[dest] = std::move(member);
							if (structLevel)
								pendingStructAttributes[structLevel - 1].push_back(dest);
						}
					}
					pendingStructAttributes.pop_back();
					NextLine(c, pos, size);
					string declaration((structLevel + 1) * 2, ' ');
					declaration += "} " + instance;
					if (!structLevel)
						declaration += " : packoffset(c" + to_string(offset / 16) + ")";
					declaration += BufferInitializer(c, pos, size, startKey) + ";\n\n";
					mOutput.insert(mOutput.end(), declaration.begin(), declaration.end());
					--structLevel;
					continue;
				}
				// Read declaration.
				// With very long names, the disassembled code can have no space at the end, like:
				//   float2 __0RealtimeReflMul__1EnvCubeReflMul__2__3;// Offset:   96 Size:     8
				// This caused the %s %s to fail, so now looking specifically for required semicolon.
				char type[16]; type[0] = 0;
				numRead = sscanf_s(c + pos, "// %s %[^;]", type, UCOUNTOF(type), name, UCOUNTOF(name));
				if (numRead != 2)
				{
					logDecompileError("Error parsing buffer item: " + string(c + pos, min(size - pos, size_t(80))));
					return;
				}
				string modifier;
				BufferEntry e;
				e.isRowMajor = false;
				if (!strcmp(type, "row_major") || !strcmp(type, "column_major"))
				{
					e.isRowMajor = !strcmp(type, "row_major");
					modifier = type;
					modifier.push_back(' ');
					numRead = sscanf_s(c + pos, "// %s %s %[^;]", buffer, UCOUNTOF(buffer), type, UCOUNTOF(type), name, UCOUNTOF(name));
					if (numRead != 3)
					{
						logDecompileError("Error parsing buffer item: " + string(c + pos, min(size - pos, size_t(80))));
						return;
					}
				}
				pos += 2;
				while (pos < size && c[pos] != '/') pos++;
				int offset = 0;
				numRead = sscanf_s(c + pos, "// Offset: %d", &offset);
				if (numRead != 1 || offset < 0 || offset >= 65536)
				{
					logDecompileError("7 Error parsing buffer offset: " + string(c + pos, min(size - pos, size_t(80))));
					return;
				}
				string memberName = BufferMemberName(name, bufferRegister, structLevel >= 0);
				e.Name = memberName;
				// Minimum precision cbuffer members still occupy complete 32-bit lanes.
				if (!strncmp(type, "min16", 5) || !strncmp(type, "min12", 5) || !strncmp(type, "min10", 5))
					memmove(type, type + 5, strlen(type + 5) + 1);
				GetBufferLayout(e, type);
				if (e.matrix && e.vectors == 1 && structLevel < 0 && offset % 16)
				{
					// FXC packs a one-vector matrix alongside scalars, but rejects an explicit
					// component packoffset on matrix declarations. Emit its storage vector.
					char *dimension = strchr(type, 'x') - 1;
					*dimension = '0' + e.components;
					dimension[1] = 0;
					e.matrix = false;
					modifier.clear();
				}
				e.bt = TranslateType(type);

				// Check binary type.
				/*
				for (int nBuf = 0; nBuf < shader->sInfo.ui32NumConstantBuffers; ++nBuf)
				{
				if (shader->sInfo.psConstantBuffers[nBuf].Name.compare(i->first)) continue;
				ConstantBuffer &cBuf = shader->sInfo.psConstantBuffers[nBuf];
				for (vector<ShaderVar>::iterator svar = cBuf.asVars.begin(); svar != cBuf.asVars.end(); ++svar)
				{
				if (svar->Name.compare(name)) continue;
				// Check type.
				DataType binaryType = TranslateTypeBin(*svar, type);
				}
				}
				*/

				// Uses projection matrix?
				if (e.bt == DT_float4x4 && e.Name.find("Projection") != string::npos)
				{
					eolPos = strchr(c + pos, '\n');
					// Used?
					if (*(eolPos - 1) != ']')
						mUsesProjection = true;
				}

				// SR3 variant of projection matrix.
				if (e.bt == DT_float4x4 && e.Name.find("projTM") != string::npos)
				{
					eolPos = strchr(c + pos, '\n');
					// Used?
					if (*(eolPos - 1) != ']')
						mUsesProjection = true;
				}

				// This section previously made a distinction for the floatYxZ formats, assuming that they were not able to
				// be arrays.  That's untrue, so they were added into the for loop to create the array elements possible.
				// This fixes a series of array out of bounds errors for anything using these floatYxZ matrices.

				// Look for array based elements.  We need an mCBufferData element for each possible array element, to match
				// possible uses of those offsets in the ASM code.
				size_t ep = e.Name.find('[');
				int numElements = 1;
				if (ep != string::npos)
				{
					// Register each array element.
					if (sscanf_s(e.Name.c_str() + ep + 1, "%d", &numElements) != 1 || numElements < 1)
					{
						logDecompileError("Invalid constant buffer array size: " + e.Name);
						return;
					}
					e.strides.push_back(e.vectors);
				}

				// Earlier layout experiments (the column-major sizes below were reversed).
				// float3x3 would be 36 bytes, more than 32, hence it snaps to 48.
				// float4x3 and float3x4 are directly 48 bytes.
				// This is assuming the compiled layed these out the same way, but why wouldn't it.
				// Swapped
				// float3x4 means: 3 rows (hor), 4 columns (vert)
				// float4x3 means: 4 rows (hor), 3 columns (vert)
				// Cbuffers are aligned by float4 size (4*4 bytes, 16).
				// Matrix stored as arrays of columns, each column a vector (padded to 16 bytes (float4))
				// Memory layout is column by column,
				// so float3x4 directly takes 48 bytes, its raw size, with no padding, but
				// float4x3 takes 64, because each column pads a row value (float3 padded to float4).
				// But with "row_major", the matrix is stored as an array of rows instead of columns, each row is stored consecutively in memory
				// Memory layout is row by row,
				// so the float3x4 vs float4x3 situation is inverted.
				//TODO: order inverted
				// Original
				// Flip the sizes to handle it correctly below
				// Not positive this is right (it seems good now?
				// Non-array versions of floatYxZ
				// Nearly sure this missing nesting was a bug
				// Non-array versions of scalar entities like float4
				//assert(getDataTypeSize(e.bt, e.isRowMajor) == 4); // It might be ok anyway
				// Correct possible invalid array size. (16 byte boundaries)
				if (e.vectors < 1 || e.vectors > 4 || e.components < 1 || e.components > 4 ||
					numElements > (4096 - offset / 16) / e.vectors)
				{
					logDecompileError("Invalid constant buffer layout: " + e.Name);
					return;
				}
				string baseName = e.Name.substr(0, ep);
				for (int element = 0; element < numElements; ++element)
				{
					if (ep != string::npos)
						e.Name = baseName + "[" + to_string(element) + "]";
					for (int row = 0; row < e.vectors; ++row)
					{
						BufferEntry rowEntry = e;
						rowEntry.matrixRow = row;
						if (rowEntry.isDouble && !rowEntry.matrix && rowEntry.doubleElems > 2)
							rowEntry.components = (row == 0) ? 4 : (rowEntry.doubleElems - 2) * 2;
						int key = (bufferRegister << 16) + offset + (element * e.vectors + row) * 16;
						mCBufferData[key] = rowEntry;
						if (structLevel >= 0)
							pendingStructAttributes.back().push_back(key);
					}
				}

				// Default value?
				NextLine(c, pos, size);
				string declaration((structLevel + 2) * 2, ' ');
				declaration += modifier + type + " " + memberName;
				if (structLevel < 0)
				{
					declaration += " : packoffset(c" + to_string(offset / 16);
					if (offset % 16)
						declaration += string(".") + "xyzw"[(offset % 16) / 4];
					declaration += ")";
				}
				declaration += BufferInitializer(c, pos, size, (bufferRegister << 16) + offset);
				declaration += ";\n";
				mOutput.insert(mOutput.end(), declaration.begin(), declaration.end());
			} while (pos < size && strncmp(c + pos, "// }", 4));
			
			// Write closing declaration.
			const char *endBuffer = "}\n";
			mOutput.insert(mOutput.end(), endBuffer, endBuffer + strlen(endBuffer));
		}
	}

	// TODO: Convert other parsers to use this helper
	static size_t find_next_header(const char *headerid, const char *c, size_t pos, size_t size)
	{
		size_t header_len = strlen(headerid);

		while (pos < size - header_len) {
			if (!strncmp(c + pos, headerid, header_len))
				return pos;
			else
				NextLine(c, pos, size);
		}

		return 0;
	}

	bool warn_if_line_is_not(const char *expect, const char *c)
	{
		if (strncmp(c, expect, strlen(expect))) {
			logDecompileError("WARNING: Unexpected string in shader"
					"\n  Expected: " + string(expect) +
					"\n     Found: " + string(c, 80));
			return true;
		}
		return false;
	}

	void ParseStructureDefinitions(Shader *shader, const char *c, size_t size)
	{
		// Pulls out struct type declaration for structured buffers.
		// These will be referenced later when parsing the resource
		// bindings and any structured load/write instructions.
		//
		// - The struct definition in the assembly comment can be
		//   directly added to HLSL with only minimal changes:
		//   - We strip the $Element syntax from the end
		//   - We need to add a struct type name for shader model 4
		//     (SM5 already includes the type name we will use)
		//   - We need to strip type names from any embedded structs
		//
		// - We will need to note down which member is at each offset
		//   for use in later load instructions.
		//
		// TestShaders\resource_types* include test cases for these.

		size_t pos = 0;
		size_t spos, fpos;
		char bind_name[256];
		char type_name_buf[256];
		string type_name;
		int n;
		string hlsl;

		while (pos = find_next_header("// Resource bind info for ", c, pos, size)) {
			n = sscanf_s(c + pos, "// Resource bind info for %s", bind_name, UCOUNTOF(bind_name));
			if (n != 1) {
				logDecompileError("Error parsing structure bind name: " + string(c + pos, min(size - pos, size_t(80))));
				continue;
			}
			NextLine(c, pos, size);

			warn_if_line_is_not("// {\n", c + pos);
			NextLine(c, pos, size);
			warn_if_line_is_not("//\n", c + pos);
			NextLine(c, pos, size);

			if (!strncmp(c + pos, "//   struct ", 12)) {
				// Shader model 5 has a type name after the
				// struct. We can't do this scanf without first
				// checking for this case since " " also
				// matches "\n" in scanf:
				n = sscanf_s(c + pos + 12, "%s", type_name_buf, UCOUNTOF(type_name_buf));
				if (n != 1) {
					logDecompileError("Error parsing structure type name: " + string(c + pos, min(size - pos, size_t(80))));
					continue;
				}
				type_name = type_name_buf;
			} else if (!strncmp(c + pos, "//   struct\n", 12)) {
				// Shader model 4 lacks a type name after the
				// struct, so we have to invent one.
				string bn = bind_name;
				size_t br = bn.find('[');
				if (br != string::npos) bn.resize(br);
				type_name = bn + "_type";
			} else {
				// Primitive type, not a structure
				size_t start = pos + 5;
				bool rowMajor = !strncmp(c + start, "row_major ", 10);
				if (rowMajor) start += 10;
				else if (!strncmp(c + start, "column_major ", 13)) start += 13;
				n = 0;
				sscanf_s(c + start, "%s $Element;%n", type_name_buf, UCOUNTOF(type_name_buf), &n);
				if (!n) {
					logDecompileError("Error parsing primitive structure type: " + string(c + pos, min(size - pos, size_t(80))));
					continue;
				}
				string element = type_name_buf;
				if (rowMajor)
				{
					string alias = "RowMajor_" + element;
					if (mStructuredBufferUsedNames.insert(alias).second)
					{
						string def = "typedef row_major " + element + " " + alias + ";\n";
						mOutput.insert(mOutput.end(), def.begin(), def.end());
					}
					element = alias;
				}
				string bn = bind_name;
				size_t br = bn.find('[');
				mStructuredBufferTypes[bn] = element;
				if (br != string::npos) mStructuredBufferTypes[bn.substr(0, br)] = element;
				continue;
			}
			{
				string bn = bind_name;
				size_t br = bn.find('[');
				mStructuredBufferTypes[bn] = type_name;
				if (br != string::npos) mStructuredBufferTypes[bn.substr(0, br)] = type_name;
			}
			if (!mStructuredBufferUsedNames.insert(type_name).second) {
				// The same type name has been used previously.
				// Assuming the contents is going to be the same
				// and skipping redefining it.
				continue;
			}
			NextLine(c, pos, size);

			warn_if_line_is_not("//   {\n", c + pos);
			NextLine(c, pos, size);
			warn_if_line_is_not("//       \n", c + pos);
			NextLine(c, pos, size);

			hlsl = "\nstruct " + string(type_name) + "\n{\n";

			while (true) {
				// Strip comments:
				if (warn_if_line_is_not("//", c + pos))
					break;
				spos = pos + 2;

				// Strip first level of indentation if present:
				if (!strncmp(c + spos, "   ", 3))
					spos += 3;

				// Check if done signified by "} $Element;",
				// but for safety only checking "}"
				if (!strncmp(c + spos, "}", 1))
					break;

				// Find first non-blank character (without stripping):
				fpos = spos + strspn(&c[spos], " ");

				// Strip type names from inline embedded structs.
				// If these were declared separately in the
				// original HLSL they will have a valid type
				// name here, but if they were declared inline
				// they will have a placeholder name of
				// "parent_type::<unnamed>" instead. Either way
				// the HLSL we are generating will have these
				// inlined where specifying a type name is
				// illegal, so we have to strip it. We also
				// clean up the whitespace around these while
				// we're at it.
				if (!strncmp(&c[fpos], "struct ", 7) || !strncmp(&c[fpos], "struct\n", 7)) {
					hlsl += string(c, spos, fpos - spos) + "struct {\n";
					NextLine(c, pos, size); // struct typename
					warn_if_line_is_not("{\n", c + pos + strspn(c + pos, "/ "));
					NextLine(c, pos, size); // {
					warn_if_line_is_not("\n", c + pos + strspn(c + pos, "/ "));
					NextLine(c, pos, size); // blank
				} else {
					// Add the stripped line to the HLSL output, unless blank:
					NextLine(c, pos, size);
					if (c[fpos] != '\n')
						hlsl += string(c, spos, pos - spos);
				}
			}
			hlsl += "};\n";
			mOutput.insert(mOutput.end(), hlsl.begin(), hlsl.end());
		}
	}

	static void applySwizzleLiteral(char *right, char *right2, bool useInt, size_t pos, char idx[4], bool allowScalar = false)
	{
		// Single literal?
		const char *end = strrchr(right, ')');
		if (!end || end < right + 2 || !pos)
		{
			strcpy_s(right2, opcodeSize, "0");
			return;
		}
		string args(right + 2, end - (right + 2));
		if (args.find(',') == string::npos)
		{
			strcpy_s(right2, opcodeSize, args.c_str());
			return;
		}

		// Only integer values?
		// Keep the original tokens. Rounding through float loses bits in integer masks.
		string values[4];
		size_t start = 0;
		for (int i = 0; i < 4; ++i)
		{
			size_t comma = args.find(',', start);
			values[i] = args.substr(start, comma - start);
			if (comma == string::npos)
				break;
			start = comma + 1;
		}
		if (allowScalar && pos > 1)
		{
			const string first = values[idx[0]].empty() ? "0" : values[idx[0]];
			bool allSame = true;
			for (size_t i = 1; i < pos; ++i)
			{
				const string current = values[idx[i]].empty() ? "0" : values[idx[i]];
				if (current != first)
				{
					allSame = false;
					break;
				}
			}
			if (allSame)
			{
				strcpy_s(right2, opcodeSize, first.c_str());
				return;
			}
		}
		string result;
		if (pos > 1)
			result = string(useInt ? "int" : "float") + to_string(pos) + "(";
		for (size_t i = 0; i < pos; ++i)
		{
			if (i)
				result += ',';
			const string &value = values[idx[i]];
			result += value.empty() ? "0" : value;
		}
		if (pos > 1)
			result += ')';
		strcpy_s(right2, opcodeSize, result.c_str());
	}

	void applySwizzle(const char *left, char *right, bool useInt = false, bool allowScalar = false)
	{
		char right2[opcodeSize];

		if (strlen(right) == 0) {
			// If we have been called without a second parameter
			// for any reason, bail out now before we corrupt the
			// heap later
			logDecompileError("applySwizzle called with no second parameter: " + string(left));
			return;
		}

		if (right[strlen(right) - 1] == ',') right[strlen(right) - 1] = 0;

		// Strip sign and absolute, so they can be re-added at the end.
		bool absolute = false, negative = false;
		if (right[0] == '-')
		{
			negative = true;
			strcpy_s(right2, sizeof(right2), &right[1]);
			strcpy_s(right, opcodeSize, right2);
		}
		if (right[0] == '|')
		{
			absolute = true;
			strncpy_s(right2, sizeof(right2), &right[1], strlen(right) - 2);
			strcpy_s(right, opcodeSize, right2);
		}

		//dx9
		string absTemp = right;

		size_t absPos = absTemp.find("_abs");
		if (absPos != -1)
		{
			absTemp.replace(absPos, 4, "");
			strcpy_s(right, opcodeSize, absTemp.c_str());
			absolute = true;
		}
		//dx9


		// Fairly bold change here- this fetches the source swizzle from 'left', and it previously would
		// find the first dot in the string.  That's not right for left side array indices, so I changed it
		// to look for the far right dot instead.  Should be correct, but this is used everywhere.
		const char *strPos = strrchr(left, '.');
		char idx[4] = { -1, -1, -1, -1 };
		char map[4] = { 3, 0, 1, 2 };
		size_t pos = 0;							// Used as index into string buffer
		strPos = strPos && !strchr(strPos, ']') ? strPos + 1 : "x";
		while (*strPos >= 'w' && *strPos <= 'z' && pos < 4)
			idx[pos++] = map[*strPos++ - 'w'];

		// Scalar system values have no source swizzle, even when the destination is .y or .zw.
		if (!strcmp(right, "vPrim") || !strcmp(right, "vGSInstanceID") || !strcmp(right, "vCoverage") ||
			!strcmp(right, "vThreadIDInGroupFlattened") || !strcmp(right, "vOutputControlPointID") ||
			!strcmp(right, "vForkInstanceID") || !strcmp(right, "vJoinInstanceID") || !strcmp(right, "vInnerCoverage"))
			strcpy_s(right2, right);
		// literal?
		else if (right[0] == 'l')
			applySwizzleLiteral(right, right2, useInt, pos, idx, allowScalar);
		else if (right[0] == 'c' && right[1] != 'b')
		{
			//dx9 const register, start with c
			// FIXME: Refactor this into a dedicated function

			char * result = strrchr(right, '.');
			if (!result || strchr(result, ']'))		//if don't have swizzle info，add .xyzw
			{
				strcat_s(right, opcodeSize, ".xyzw");
			}

			strPos = strrchr(right, '.') + 1;
			strncpy(right2, right, strPos - right);
			right2[strPos - right] = 0;
			pos = strlen(right2);
			// Single value?
			if (strlen(right) - strlen(right2) == 1)
				strcpy(right2, right);
			else
			{
				for (int i = 0; i < 4 && idx[i] >= 0; ++i)
					right2[pos++] = strPos[idx[i]];
				right2[pos] = 0;
			}

			const char *strPos1 = strrchr(right2, '.') + 1;
			char idx1[4] = { -1, -1, -1, -1 };
			size_t pos1 = 0;
			while (*strPos1 && pos1 < 4)
				idx1[pos1++] = map[*strPos1++ - 'w'];

			char buff[opcodeSize];
			char suffix[opcodeSize];
			char * pos = strchr(right2, '.');
			if (pos != NULL)
			{
				strncpy(buff, right2, pos - right2);
				buff[pos - right2] = 0;
				size_t len = strlen(right2) - (right2 - pos) - 1;
				strncpy(suffix, pos + 1, len);
				suffix[len] = 0;
			}
			else
			{
				strcpy_s(buff, opcodeSize, right2);
				suffix[0] = 0;
			}

			int index = atoi(&buff[1]);

			std::map<int, string>::iterator it = mUniformNames.find(index);
			if (it != mUniformNames.end())
			{
				string temp = right;
				temp.replace(0, strlen(buff), it->second);
				strcpy_s(buff, opcodeSize, temp.c_str());
			}

			std::map<int, ConstantValue>::iterator cit = mConstantValues.find(index);
			if (cit != mConstantValues.end())
			{
				sprintf_s(buff, opcodeSize, "%s", right2);

				for (int i = 0; i < 4 && idx1[i] >= 0; ++i)
				{
					if (idx1[i] == 0)
					{
						sprintf_s(buff, opcodeSize, "%s %f", buff, cit->second.x);
					}
					else if (idx1[i] == 1)
					{
						sprintf_s(buff, opcodeSize, "%s %f", buff, cit->second.y);
					}
					else if (idx1[i] == 2)
					{
						sprintf_s(buff, opcodeSize, "%s %f", buff, cit->second.z);
					}
					else if (idx1[i] == 3)
					{
						sprintf_s(buff, opcodeSize, "%s %f", buff, cit->second.w);
					}
				}
			}

			strcpy_s(right2, opcodeSize, buff);
		/*else if (right[0] == 'v')
		+		{
		+			strcpy_s(right2, opcodeSize, right);
		+		}*/
		//dx9
		}
		else
		{
			//dx9
			char * result = strrchr(right, '.');
			if (!result || strchr(result, ']'))		//if don't have swizzle info，add .xyzw
			{
				strcat_s(right, opcodeSize, ".xyzw");
			}
			//dx9

			strPos = strrchr(right, '.');
			if (!strPos) {
				// If there's no '.' in the string, strrchr
				// will have returned a NULL pointer. If we
				// were to continue we would write a 0 to a
				// random location since right2[1-right] will
				// run off the start of the buffer.
				//
				// XXX With the addition of the above default
				// swizzle, this should no longer be possible.
				// Leaving this error path in anyway just in
				// case since memory corruption is not fun.
				logDecompileError("applySwizzle 2nd parameter missing '.': " + string(right));
				return;
			}
			++strPos;
			strncpy(right2, right, strPos - right);
			right2[strPos - right] = 0;
			pos = strlen(right2);
			// Single value?
			if (strlen(right) - strlen(right2) == 1)
				strcpy(right2, right);
			else
			{
				for (int i = 0; i < 4 && idx[i] >= 0; ++i)
					right2[pos++] = strPos[idx[i]];
				right2[pos] = 0;
			}

			// Buffer reference?  
			//  This section was doing some char-by-char indexing into the search string 'right2', and has been
			//  changed to just use sscanf_s as a more reliable way of parsing, although it's a risky change.
			if (!strncmp(right2, "cb", 2) || !strncmp(right2, "icb[", 4))
				ResolveBufferOperand(right2);
		}
		if (!useInt && isNativeUintInput(right2))
		{
			string wrapped = (absolute || negative ? "asfloat(" : "asfloatbits(") + string(right2) + ")";
			strcpy_s(right2, opcodeSize, wrapped.c_str());
		}
		if (absolute && negative)
			sprintf_s(right, opcodeSize, "-abs(%s)", right2);
		else if (absolute)
			sprintf_s(right, opcodeSize, "abs(%s)", right2);
		else if (negative)
			sprintf_s(right, opcodeSize, "-%s", right2);
		else
			strcpy_s(right, opcodeSize, right2);		// All input params are 128 char arrays, like op1, op2, op3
	}


	char statement[opcodeSize],
		op1[opcodeSize], op2[opcodeSize], op3[opcodeSize], op4[opcodeSize], op5[opcodeSize], op6[opcodeSize], op7[opcodeSize], op8[opcodeSize],
		op9[opcodeSize], op10[opcodeSize], op11[opcodeSize], op12[opcodeSize], op13[opcodeSize], op14[opcodeSize], op15[opcodeSize];
	bool preciseInstruction = false;
	int ReadStatement(const char *pos)
	{
		preciseInstruction = false;
		// Kill newline.
		string line(pos, strcspn(pos, "\r\n"));
		char *fields[] = { statement, op1, op2, op3, op4, op5, op6, op7, op8, op9, op10, op11, op12, op13, op14, op15 };
		for (char *field : fields) field[0] = 0;

		// Cull the [precise] from any instruction using it by moving down all opcodes to recreate
		// the instruction, minus the 'precise'.  ToDo: add 'precise' keyword to output variable.
		// e.g. mov [precise(xy)] r1.xy, v1.xyxx
		// to   mov r1.xy, v1.xyxx
		// Was previously a subroutine to CollectBrackets, but generated a lot of warnings, so putting it inline allows
		// the automatic CRT_SECURE macros to find the sizes.
		//  CollectBrackets(op1, op2, op3, op4, op5, op6, op7, op8, op9, op10, op11, op12, op13, op14, op15);
		// Keep literals, relative addresses and extended opcodes together regardless of whitespace.
		int count = 0;
		size_t i = 0;
		while ((i = line.find_first_not_of(" \t", i)) != string::npos)
		{
			if (line.compare(i, 8, "[precise") == 0)
			{
				preciseInstruction = true;
				i = line.find(']', i);
				if (i == string::npos) return 0;
				++i;
				// FXC sometimes inserts the precise modifier in the middle of the opcode.
				if (count == 1 && i < line.size() && line[i] == '(')
				{
					line = string(statement) + line.substr(i);
					i = 0;
					count = 0;
				}
				continue;
			}
			if (line.compare(i, 4, "{min") == 0 || line.compare(i, 4, "{def") == 0)
			{
				i = line.find('}', i);
				if (i == string::npos) return 0;
				++i;
				// FXC puts the precision modifier inside absolute value bars, e.g. |r0.xy {min16f}|.
				if (i < line.size() && line[i] == '|' && count > 1)
				{
					char *operand = fields[count - 1];
					size_t length = strlen(operand);
					if (length + 1 >= opcodeSize) return 0;
					operand[length] = '|';
					operand[length + 1] = 0;
					++i;
				}
				if (i < line.size() && line[i] == ',') ++i;
				continue;
			}

			int depth = 0;
			string token;
			for (; i < line.size(); ++i)
			{
				char ch = line[i];
				if (ch == ' ' || ch == '\t')
				{
					if (!depth) break;
					continue;
				}
				if (ch == '(' || ch == '[') ++depth;
				if (ch == ')' || ch == ']') --depth;
				token += ch;
			}
			if (depth != 0 || count == _countof(fields)) return 0;
			if (model51 && count)
			{
				ReadDescriptor(token, line, i);
				if (line.compare(i, 7, " space=") == 0 && !token.empty() && token.back() == ',')
				{
					token.pop_back();
					i = line.size();
				}
			}
			size_t reg = token.find_first_not_of("-|");
			if (reg != string::npos && mInHullPatchFunc)
			{
				if (token.compare(reg, 4, "vpc[") == 0)
					token.replace(reg, 4, "o[");
				else if (token.compare(reg, 3, "vpc") == 0 && reg + 3 < token.size() && isdigit((unsigned char)token[reg + 3]))
				{
					size_t end = reg + 3;
					while (end < token.size() && isdigit((unsigned char)token[end])) ++end;
					token.replace(reg, end - reg, "o[" + token.substr(reg + 3, end - (reg + 3)) + "]");
				}
			}
			if (reg != string::npos && (token[reg] == 'x' || token.compare(reg, 2, "v[") == 0 ||
				token.compare(reg, 2, "o[") == 0 || token.compare(reg, 5, "vicp[") == 0 || token.compare(reg, 5, "vocp[") == 0))
			{
				for (size_t begin = token.find('['); begin != string::npos; begin = token.find('[', begin + 1))
				{
					if (begin + 1 < token.size() && !isdigit((unsigned char)token[begin + 1]))
					{
						size_t end = token.find_first_of("+]", begin);
						if (end == string::npos) return 0;
						token.insert(end, ")").insert(begin + 1, "asint(");
						begin = end + 7;
					}
				}
			}
			if (token.size() >= opcodeSize) return 0;
			strcpy_s(fields[count++], opcodeSize, token.c_str());
			if (count == 1 && (token == "dcl_immediateConstantBuffer" || token == "{")) break;
		}
		return count;
	}

	string replaceInt(string input)
	{
		float number;
		if (sscanf_s(input.c_str(), "%f", &number) != 1)
			return input;
		if (floor(number) != number)
			return input;
		char buffer[64];
		sprintf(buffer, "%d", (int)number);
		return buffer;
	}

	string GetSuffix(char *s, int index)
	{
		if (s[strlen(s) - 1] == ',') s[strlen(s) - 1] = 0;
		char *dotPos = strrchr(s, '.');
		// Single byte?
		if (dotPos && dotPos[1] >= 'w' && dotPos[1] <= 'z')
		{
			string buffer = s;
			size_t targetPos = buffer.find_last_of('.');
			buffer[targetPos + 1] = dotPos[1 + index];
			buffer.resize(targetPos + 2);
			if (!buffer.substr(0, 4).compare("abs("))
				buffer.push_back(')');
			return buffer;
		}
		// Single literal?
		if (!strchr(s, ','))
		{
			return s;
		}
		// Vector literal.
		if (index == 0)
		{
			string buffer = strchr(s, '(') + 1;
			buffer.resize(buffer.find(','));
			return replaceInt(buffer);
		}
		if (index == 1)
		{
			string buffer = strchr(s, ',') + 1;
			buffer.resize(buffer.find_first_of(",)"));
			return replaceInt(buffer);
		}
		if (index == 2)
		{
			dotPos = strchr(s, ',') + 1;
			char *endPos = strchr(dotPos, ',');
			if (!endPos) endPos = strchr(dotPos, ')');
			string buffer = endPos + 1;
			buffer.resize(buffer.find_first_of(",)"));
			return replaceInt(buffer);
		}
		string buffer = strrchr(s, ',') + 1;
		buffer.resize(buffer.rfind(')'));
		return replaceInt(buffer);
	}

	// This was expected to take input of the form 
	//	r1.xyxx
	// and decide how to truncate it based on the input type of Texture2D, 3D or Cube.
	// If it's Texture2D for example, that would trim to only the first two elements
	// as a 2D texture, so r1.xy
	//
	// This failed for constants of the form 
	//	float4(0.5, 0.5, 0, 0)
	// which were found in AC3.
	// The fix is to look for that constant format too, and if we see those, truncate
	// the constant to match.  So, for example, float4(0.5, 0.5, 0, 0) with Texture2D
	// becomes float2(0.5, 0.5) as the two elements. 

	// Select the source lanes before applySwizzle resolves literals, cbuffers and input aliases.
	static int textureDimensions(const string &type)
	{
		if (type.find("Texture1D") != string::npos || type.find("Buffer") != string::npos) return 1;	// float .x
		if (type.find("Texture2D") != string::npos) return 2;	// float2 .xy
		// if (!strncmp(textype, "TextureCube", 11) || !strncmp(textype, "TextureCubeArray", 11))
		return 3;	// float3 .xyz
	}

	static string componentMask(int count)
	{
		return string(".xyzw", count + 1);
	}

	static string textureMask(const string &type, bool load = false, bool gradient = false)
	{
		int width = textureDimensions(type);
		if (!gradient && type.find("Array") != string::npos)
			++width;
		// Normal variant like r1.xyxx
		// now: float2(x,y)
		// now: float3(x,y,z)
		// left as: float4(x,y,z,w)
		if (!load)
			return componentMask(width);	// float4 .xyzw

		// This routine was expecting only r0.xyz type input parameters, but we can also get float4(0,0,0,0) type
		// inputs as constants to things like .Load().  If it's a constant of any form, leave it unchanged.
		// The reason there is a second version of this .xyzw truncator, is because this version is for the _LD
		// operands, and for that version it's one parameter larger.  Texture2D is 3 components, not 2 for this one.
		// The extra bracket for comparison is to avoid early mismatch like Texture1D instead of Texture1DArray.
		// DXBC ld always reads the mip from .w, even on 1D and 2D textures.
		if (type.find("Buffer") != string::npos) return ".x";	// int  .x
		if (type.find("Texture2DMS") != string::npos) return componentMask(width);
		if (width == 1) return ".xw";	// int2 .xy
		if (width == 2) return ".xyw";	// int3 .xyz
		return ".xyzw";	// int4 .xyzw
	}

	// Lops off excess mask/swizzle for textures of float1/2/3 or other vector
	// types to eliminate invalid subscript errors
	// A read can replicate the same component across multiple lanes. Only stores need the element width.
	static int textureElementWidth(const string &type)
	{
		// Search for the end of the type, either a comma
		// (Texture2DMS<float,2>) or the closing >
		size_t end = type.find_first_of(",>");
		if (end == 0 || end == string::npos)
			return 4;
		switch (type[end - 1])
		{
			case '4': return 4; // float4
			case '3': return 3; // float3
			case '2': return 2; // float2
			default: return 1; // float1, float, etc
		}
	}

	static bool integerTexture(const string &type)
	{
		return type.find("<int") != string::npos || type.find("<uint") != string::npos;
	}

	string textureOperand(char *op, const Operand &operand, const string &mask, bool integer = false, bool allowUint = false)
	{
		applySwizzle(mask.c_str(), fixImm(op, operand, integer), integer);
		return ci(integer ? (allowUint && isNativeUintInput(op) ? op : convertToInt(op)) : op);
	}

	static string textureOffset(const Instruction &instr, const string &type)
	{
		if (!instr.bAddressOffset)
			return "";
		auto offset = [](int value) { return to_string(value >= 8 ? value - 16 : value); };
		int width = textureDimensions(type);
		string x = offset(instr.iUAddrOffset);
		if (width == 1) return ", " + x;
		string xy = x + ", " + offset(instr.iVAddrOffset);
		if (width == 2) return ", int2(" + xy + ")";
		return ", int3(" + xy + ", " + offset(instr.iWAddrOffset) + ")";
	}

	static string defaultTexOffset(const string &type)
	{
		int width = textureDimensions(type);
		if (width == 1) return "0";
		if (width == 2) return "int2(0, 0)";
		return "int3(0, 0, 0)";
	}

	string readDoublePair(const Operand &op, const char *rawText, int pairIdx)
	{
		string expr;
		if (op.eType == OPERAND_TYPE_IMMEDIATE64)
		{
			uint64_t bits = 0;
			const int idx = op.iNumComponents > 1 ? pairIdx : 0;
			memcpy(&bits, &op.adImmediates[idx], sizeof(bits));
			char buf[64];
			sprintf_s(buf, "asdouble(0x%08xu, 0x%08xu)", static_cast<uint32_t>(bits), static_cast<uint32_t>(bits >> 32));
			return string(buf);
		}
		static const char *swiz[4] = { ".x", ".y", ".z", ".w" };
		char lo[opcodeSize], hi[opcodeSize];
		const char *base = rawText;
		while (base[0] == '-' || base[0] == '|') ++base;
		strcpy_s(lo, base);
		strcpy_s(hi, base);
		size_t lenLo = strlen(lo);
		if (lenLo && lo[lenLo - 1] == '|') lo[lenLo - 1] = 0;
		size_t lenHi = strlen(hi);
		if (lenHi && hi[lenHi - 1] == '|') hi[lenHi - 1] = 0;
		applySwizzle(swiz[pairIdx * 2], lo);
		applySwizzle(swiz[pairIdx * 2 + 1], hi);
		expr = "asdouble(asuint(" + ci(lo) + "), asuint(" + ci(hi) + "))";
		if (op.eModifier == OPERAND_MODIFIER_ABS) expr = "abs(" + expr + ")";
		else if (op.eModifier == OPERAND_MODIFIER_NEG) expr = "-(" + expr + ")";
		else if (op.eModifier == OPERAND_MODIFIER_ABSNEG) expr = "-abs(" + expr + ")";
		return expr;
	}

	static int doublePairCount(const Operand &dst)
	{
		return (dst.eSelMode == OPERAND_4_COMPONENT_MASK_MODE && dst.ui32CompMask == 0xFu) ? 2 : 1;
	}

	static int doubleDstPairSlot(const Operand &dst, int pairIdx)
	{
		return (dst.eSelMode == OPERAND_4_COMPONENT_MASK_MODE && dst.ui32CompMask == 0xCu) ? 1 : pairIdx;
	}

	static string doubleDstMask(const Operand &dst, int pairIdx)
	{
		if (dst.eSelMode == OPERAND_4_COMPONENT_MASK_MODE)
		{
			if (dst.ui32CompMask == 0xCu || pairIdx == 1) return ".zw";
		}
		return ".xy";
	}

	void writeDoublePair(char *dstText, const Operand &dst, int pairIdx, const string &expr)
	{
		string base(dstText);
		size_t dot = base.rfind('.');
		if (dot != string::npos) base.resize(dot);
		string target = base + doubleDstMask(dst, pairIdx);
		char targetBuf[opcodeSize];
		strcpy_s(targetBuf, target.c_str());
		const bool wasPrecise = preciseInstruction;
		if (wasPrecise) preciseInstruction = false;
		appendOutput("  {\n");
		if (wasPrecise)
		{
			appendOutput(("  precise double _dexact = " + expr + ";\n").c_str());
			appendOutput("  uint _dlo, _dhi; asuint(_dexact, _dlo, _dhi);\n");
		}
		else
		{
			appendOutput(("  uint _dlo, _dhi; asuint(" + expr + ", _dlo, _dhi);\n").c_str());
		}
		appendOutput(("  " + string(writeTarget(targetBuf)) + " = asfloatbits(uint2(_dlo, _dhi));\n").c_str());
		appendOutput("  }\n");
		preciseInstruction = wasPrecise;
	}

	void writeDoublePairs(char *dstText, const Operand &dst, const vector<string> &exprs)
	{
		if (exprs.size() == 1)
		{
			writeDoublePair(dstText, dst, 0, exprs[0]);
			return;
		}
		string base(dstText);
		size_t dot = base.rfind('.');
		if (dot != string::npos) base.resize(dot);
		string target = base + ".xyzw";
		char targetBuf[opcodeSize];
		strcpy_s(targetBuf, target.c_str());
		const bool wasPrecise = preciseInstruction;
		if (wasPrecise) preciseInstruction = false;
		appendOutput("  {\n");
		if (wasPrecise)
		{
			appendOutput(("  precise double _dexact0 = " + exprs[0] + ";\n").c_str());
			appendOutput(("  precise double _dexact1 = " + exprs[1] + ";\n").c_str());
			appendOutput("  uint _dlo0, _dhi0, _dlo1, _dhi1;\n");
			appendOutput("  asuint(_dexact0, _dlo0, _dhi0);\n");
			appendOutput("  asuint(_dexact1, _dlo1, _dhi1);\n");
		}
		else
		{
			appendOutput("  uint _dlo0, _dhi0, _dlo1, _dhi1;\n");
			appendOutput(("  asuint(" + exprs[0] + ", _dlo0, _dhi0);\n").c_str());
			appendOutput(("  asuint(" + exprs[1] + ", _dlo1, _dhi1);\n").c_str());
		}
		appendOutput(("  " + string(writeTarget(targetBuf)) + " = asfloatbits(uint4(_dlo0, _dhi0, _dlo1, _dhi1));\n").c_str());
		appendOutput("  }\n");
		preciseInstruction = wasPrecise;
	}

	string resourceSwizzle(char *resource)
	{
		if (strcmp(op1, "null") == 0) return "";
		applySwizzle(op1, resource);
		const char *mask = strrchr(resource, '.');
		return mask ? mask : "";
	}

	void writeTextureResult(const Instruction &instr, string expression, bool integer = false)
	{
		if (strcmp(op1, "null") == 0)
		{
			appendOutput(("  " + expression + ";\n").c_str());
			return;
		}
		if (integer)
			expression = "asfloatbits(" + expression + ")";
		if (instr.bSaturate)
			expression = "saturate(" + expression + ")";
		appendOutput(("  " + string(writeTarget(op1)) + " = " + expression + ";\n").c_str());
		removeBoolean(op1);
	}

	void remapTarget(char *target)
	{
		char *pos = strchr(target, ',');
		if (pos) *pos = 0;
	}

	void stripMask(char *target)
	{
		char *pos = strchr(target, '.');
		if (pos) *pos = 0;
	}

	char *writeTarget(char *target)
	{
		StringStringMap::iterator i = mRemappedOutputRegisters.find(target);
		if (i != mRemappedOutputRegisters.end())
			strcpy_s(target, opcodeSize, i->second.c_str());		// only used for opcode strings.
		if (mInHullPatchFunc && target[0] == 'o' && isdigit((unsigned char)target[1]))
		{
			string s(target);
			size_t end = 1;
			while (end < s.size() && isdigit((unsigned char)s[end])) ++end;
			string rew = "o[" + s.substr(1, end - 1) + "]" + s.substr(end);
			strcpy_s(target, opcodeSize, rew.c_str());
		}
		return target;
	}

	string ci(string input)
	{
		vector<pair<string, string> >::iterator i;
		for (i = mRemappedInputRegisters.begin(); i != mRemappedInputRegisters.end(); ++i)
		{
			const char *pos = strstr(input.c_str(), i->first.c_str());
			if (pos)
			{
				string ret(input.c_str(), pos);
				return ret + i->second + string(pos + strlen(i->first.c_str()));
			}
		}
		return input;
	}


	// Only necessary for opcode_AND when used as boolean tests.
	// Converts literals of the form: l(0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000) to l(1.0, 1.0, 1.0, 1.0)

	// In the microsoft world, 10 year old C specs are not interesting, so no stdclib function exists here for float,
	// and the std::hexfloat i/o stream fails to handle 32 bits properly. It's quite sad how weak this stuff is.
	// This took quite a long time to figure out how to make it work properly.  The easist answer seemed to be
	// to use reinterpret_cast from uint to float, but that appears to be unnecessary, as the %x assigned directly
	// to a float seems to work properly (but is not documented.)

	// 1/1/15: New variant of l(-1) as an int, but used after a boolean state, so it's a comparison, not a bitand.
	//  This would generate a QNAN as float. Made the hex comparison more strict with 0x%x, and thus that will fail
	//  if it's an int type, and allow for converting that variant.

	// fixImm now reads these values directly from the decoded operand.
	// DXBC registers are untyped. Keep the bits in float storage until an opcode needs integers.
	char *integerOperand(char *target, bool isUnsigned) const
	{
		string arg = target;
		bool negative = !arg.empty() && arg.front() == '-';
		if (negative)
			arg.erase(0, 1);
		bool absolute = arg.compare(0, 4, "abs(") == 0 && arg.back() == ')';
		if (absolute)
			arg = arg.substr(4, arg.size() - 5);

		bool scalar = !arg.empty() && isdigit(static_cast<unsigned char>(arg[0]));
		bool vector = arg.compare(0, 3, "int") == 0 && arg.size() > 4 && arg[4] == '(';
		if (scalar || vector)
		{
			if (negative)
				arg.insert(0, "-");
			if (isUnsigned)
				arg = vector && !negative ? "u" + arg : "asuint(" + arg + ")";
			else if (scalar && (arg.compare(0, 2, "0x") == 0 || arg == "-2147483648"))
				arg = "asint(" + arg + ")";
		}
		else if (isUnsigned && !negative && !absolute && isNativeUintInput(arg))
		{
			// Already declared as a native uint/uint3 system-value input.
		}
		else
		{
			// Apply integer source modifiers after the bitcast, including -rN in iadd.
			arg = string(isUnsigned && !negative && !absolute ? "asuint(" : "asint(") + arg + ")";
			if (absolute)
				arg = "abs(" + arg + ")";
			if (negative)
				arg.insert(0, "-");
			if (isUnsigned && (negative || absolute))
				arg = "asuint(" + arg + ")";
		}
		strcpy_s(target, opcodeSize, arg.c_str());
		return target;
	}

	char *convertToInt(char *target)
	{
		// Fixup for constant buffer reads where the type may not be known due to missing headers:
		return integerOperand(target, false);
	}

	char *convertToUInt(char *target)
	{
		// Fixup for constant buffer reads where the type may not be known due to missing headers:
		return integerOperand(target, true);
	}

	// The boolean check routines had the problem that they only looked for the actual register
	// name, like r1, instead of including the component, like r1.x.  This fails in some cases
	// because another component can legally be used in between, which would not clear the 
	// boolean use case.
	// The fix here is to make the elements of the set include the swizzle components too.
	// It's not clear if the components can be broken into pieces by the compiler, like
	//  ge r0.zw
	//  and .. r0.z
	//  movc .. r0.w
	// But it makes no sense that an 'and .. r0.zw' would have one component boolean, and one not,
	// so rather than do them component by component, we'll use the whole operand.

	// Well, another example is a n "and r0.xyzw, r0.yyyy, r2.xyzw" where r0.y is set early. 
	// This requires at least single component entries in the mBooleanRegisters.

	// 12-5-15: New change to all users of addBoolean, is that they will call a small helper
	//  routine to do 'cmp', in order to return -1 or 0, instead of the HLSL 1 or 0.  This
	//  is intended to fix the problems we see where the assembly is using the -1 numerically
	//  and not as a boolean.  The helper is now just a macro "#define cmp -" to negate.

	void addBoolean(char *arg)
	{
		string op = (arg[0] == '-') ? arg + 1 : arg;
		size_t dotspot = op.find('.');
		if (dotspot == string::npos)
		{
			mBooleanRegisters.insert(op);
			return;
		}

		string reg = op.substr(0, dotspot);
		for (size_t i = dotspot + 1; i < op.length(); i++)
		{
			mBooleanRegisters.insert(reg + '.' + op[i]);
		}
	}

	bool isBoolean(char *arg)
	{
		if (mBooleanRegisters.empty())
			return false;

		string op = (arg[0] == '-') ? arg + 1 : arg;
		size_t dotspot = op.find('.');
		string operand;

		if (dotspot == string::npos)
		{
			set<string>::iterator i = mBooleanRegisters.find(op);
			return i != mBooleanRegisters.end();
		}

		string reg = op.substr(0, dotspot);
		for (size_t i = dotspot + 1; i < op.length(); i++)
		{
			// Any single component found qualifies
			// A vector select is only safe if all the selected components are masks.
			if (!mBooleanRegisters.count(reg + '.' + op[i]))
				return false;
		}
		return dotspot + 1 < op.length();
	}

	void removeBoolean(char *arg)
	{
		if (mBooleanRegisters.empty())
			return;

		string op = arg[0] == '-' ? arg + 1 : arg;
		size_t dotspot = op.find('.');
		if (dotspot == string::npos)
		{
			mBooleanRegisters.erase(op);
			return;
		}

		string reg = op.substr(0, dotspot);
		for (size_t i = dotspot + 1; i < op.length(); i++)
		{
			mBooleanRegisters.erase(reg + '.' + op[i]);
		}
	}


	static string floatLiteral(uint32_t bits)
	{
		char value[40];
		uint32_t exponent = bits & 0x7f800000;
		if ((exponent == 0 && bits != 0) || exponent == 0x7f800000)
		{
			// Preserve integer bit patterns, negative zero, infinities and NaN payloads.
			sprintf_s(value, "asfloat(0x%08xu)", bits);
		}
		else
		{
			float number;
			memcpy(&number, &bits, sizeof(number));
			sprintf_s(value, "%.9g", number);
			if (!strpbrk(value, ".eE"))
				strcat_s(value, ".0");
		}
		return value;
	}

	static bool hasSignMask(const Operand &operand)
	{
		if (operand.eType != OPERAND_TYPE_IMMEDIATE32) return false;
		for (int i = 0; i < operand.iNumComponents && i < 4; ++i)
		{
			uint32_t bits;
			memcpy(&bits, &operand.afImmediates[i], sizeof(bits));
			if (bits == 0x80000000u) return true;
		}
		return false;
	}

	static bool hasSubnormalLiteral(const Operand &operand)
	{
		if (operand.eType != OPERAND_TYPE_IMMEDIATE32)
			return false;
		for (int i = 0; i < operand.iNumComponents && i < 4; ++i)
		{
			uint32_t bits;
			memcpy(&bits, &operand.afImmediates[i], sizeof(bits));
			if ((bits & 0x007fffff) && !(bits & 0x7f800000))
				return true;
		}
		return false;
	}

	char *fixImm(char *op, const Operand &o, bool useInt = false)
	{
		if (o.eType == OPERAND_TYPE_THIS_POINTER)
		{
			strcpy_s(op, opcodeSize, "l(0,0,0,0)");
			return op;
		}
		// Check old value.
		if (o.eType != OPERAND_TYPE_IMMEDIATE32 || strncmp(op, "l(", 2))
			return op;

		// D3DDisassemble rounds each component independently and may print integers as hex.
		string literal = "l(";
		for (int i = 0; i < o.iNumComponents && i < 4; ++i)
		{
			uint32_t bits;
			memcpy(&bits, &o.afImmediates[i], sizeof(bits));
			literal += useInt ? to_string(static_cast<int32_t>(bits)) : floatLiteral(bits);
			literal += ',';
		}
		// Overwrite trailing comma to be closing paren, no matter how many literals were converted.
		literal.back() = ')';
		strcpy_s(op, opcodeSize, literal.c_str());
		return op;
	}

	void WritePatches()
	{
		bool stereoParamsWritten = false;
		const char *StereoDecl = "\n\n// Auto-fixed shader\nfloat4 stereo = StereoParams.Load(0);\nfloat separation = stereo.x;\nfloat convergence = stereo.y;";
		// float4 stereoScreenRes = StereoParams.Load(int3(2,0,0));\n  float4 stereoTune = StereoParams.Load(int3(1,0,0));";

		// Vertex shader patches
		if (!mShaderType.substr(0, 3).compare("vs_"))
		{
			bool isMono = false;
			bool screenToWorldMatrix1 = false, screenToWorldMatrix2 = false;
			string backProjectVector1, backProjectVector2;
			if (!G->BackProject_Vector1.empty())
				backProjectVector1 = G->BackProject_Vector1.substr(0, G->BackProject_Vector1.find_first_of(".,"));
			if (!G->BackProject_Vector2.empty())
				backProjectVector2 = G->BackProject_Vector2.substr(0, G->BackProject_Vector2.find_first_of(".,"));
			for (CBufferData::iterator i = mCBufferData.begin(); i != mCBufferData.end(); ++i)
			{
				if (!screenToWorldMatrix1 && i->second.Name == backProjectVector1)
					screenToWorldMatrix1 = true;
				if (!screenToWorldMatrix2 && i->second.Name == backProjectVector2)
					screenToWorldMatrix2 = true;
			}
			if (screenToWorldMatrix1 || screenToWorldMatrix2)
			{
				mOutput.push_back(0);

				char *screenToWorldPos;
				if (screenToWorldMatrix1)
				{
					backProjectVector1 += '.';
					screenToWorldPos = strstr(mOutput.data(), backProjectVector1.c_str());
				}
				else
				{
					backProjectVector2 += '.';
					screenToWorldPos = strstr(mOutput.data(), backProjectVector2.c_str());
				}
				char *viewProjectMatrix = strstr(mOutput.data(), "ViewProjectionMatrix.");
				if (screenToWorldPos)
				{
					// This is a deferred rendering vertex shader.
					isMono = true;
					// Add view direction out parameter.
					char *lastPos = 0;
					char *pos = mOutput.data();
					while (pos)
					{
						lastPos = pos;
						pos = strstr(pos + 12, " : TEXCOORD");
					}
					if (lastPos && lastPos != mOutput.data())
					{
						pos = strchr(lastPos, '\n');
						const char *viewDirectionDecl = "\nout float3 viewDirection : TEXCOORD31,";
						mOutput.insert(mOutput.begin() + (pos - mOutput.data()), viewDirectionDecl, viewDirectionDecl + strlen(viewDirectionDecl));
					}
					// Add view direction calculation.
					char buf[512];
					if (screenToWorldMatrix1)
						sprintf(buf, "  viewDirection = float3(%s);\n", G->BackProject_Vector1.c_str());
					else
						sprintf(buf, "  viewDirection = float3(%s);\n", G->BackProject_Vector2.c_str());
					mOutput.insert(mOutput.end() - 1, buf, buf + strlen(buf));
					mPatched = true;

					// If we have a projection, make mono.
					if (viewProjectMatrix)
					{
						vector<char>::iterator writePos = mOutput.end() - 1;
						if (*writePos != '\n') --writePos;
						mOutput.insert(writePos, StereoDecl, StereoDecl + strlen(StereoDecl));
						stereoParamsWritten = true;
						char buffer[256];
						sprintf(buffer, "%s.x -= separation * (%s.w - convergence);\n", mSV_Position.c_str(), mSV_Position.c_str());
						mOutput.insert(mOutput.end() - 1, buffer, buffer + strlen(buffer));
					}
				}
				mOutput.pop_back();
			}

			// Process copies of SV_Position.
			if (!isMono && G->fixSvPosition && mUsesProjection && !mSV_Position.empty())
			{
				map<string, string>::iterator positionValue = mOutputRegisterValues.find(mSV_Position);
				if (positionValue != mOutputRegisterValues.end())
				{
					size_t dotPos = positionValue->second.rfind('.');
					string rvalue = positionValue->second;
					if (dotPos > 0) rvalue = positionValue->second.substr(0, dotPos);
					// Search for same value on other outputs.
					for (map<string, string>::iterator i = mOutputRegisterValues.begin(); i != mOutputRegisterValues.end(); ++i)
					{
						// Ignore main output register
						if (!i->first.compare(mSV_Position)) continue;
						// Check for float 4 type.
						map<string, DataType>::iterator dataType = mOutputRegisterType.find(i->first);
						if (dataType == mOutputRegisterType.end() || dataType->second != DT_float4)
							continue;
						dotPos = i->second.rfind('.');
						string rvalue2 = i->second;
						if (dotPos > 0) rvalue2 = i->second.substr(0, dotPos);
						if (!rvalue2.compare(rvalue))
						{
							// Write params before return;.
							if (!stereoParamsWritten)
							{
								vector<char>::iterator writePos = mOutput.end() - 1;
								while (*writePos != '\n')
									--writePos;
								--writePos;
								while (*writePos != '\n')
									--writePos;
								mOutput.insert(writePos, StereoDecl, StereoDecl + strlen(StereoDecl));
								stereoParamsWritten = true;
							}

							// Back up to before the final return statement to output.
							vector<char>::iterator writePos = mOutput.end() - 1;
							while (*writePos != '\n')
								--writePos;
							--writePos;
							while (*writePos != '\n')
								--writePos;
							char buffer[256];
							string outputReg = i->first;
							if (outputReg.find('.') != string::npos) outputReg = outputReg.substr(0, outputReg.find('.'));
							sprintf(buffer, "\n%s.x += separation * (%s.w - convergence);", outputReg.c_str(), outputReg.c_str());
							mOutput.insert(writePos, buffer, buffer + strlen(buffer));
							mPatched = true;
						}
					}
				}
			}
			if (G->recompileVs) mPatched = true;
		}

		// Pixel shader patches.
		if (!mShaderType.substr(0, 3).compare("ps_"))
		{
			// Search for depth texture.
			bool wposAvailable = false;
			map<int, string>::iterator depthTexture;
			for (depthTexture = mTextureNames.begin(); depthTexture != mTextureNames.end(); ++depthTexture)
			{
				if (depthTexture->second == G->ZRepair_DepthTexture1)
					break;
			}
			if (depthTexture != mTextureNames.end())
			{
				long found = 0;
				for (CBufferData::iterator i = mCBufferData.begin(); i != mCBufferData.end(); ++i)
					for (unsigned int j = 0; j < G->ZRepair_Dependencies1.size(); ++j)
						if (i->second.Name == G->ZRepair_Dependencies1[j])
							found |= 1 << j;
				if (!G->ZRepair_Dependencies1.size() || found == (1 << G->ZRepair_Dependencies1.size()) - 1)
				{
					mOutput.push_back(0);
					// Search depth texture usage.
					sprintf(op1, " = %s.Sample", G->ZRepair_DepthTexture1.c_str());
					char *pos = strstr(mOutput.data(), op1);
					ptrdiff_t searchPos = 0;					// used as difference between pointers.
					while (pos)
					{
						char *bpos = pos;
						while (*--bpos != ' ');
						string regName(bpos + 1, pos);
						// constant expression?
						char *endPos = strchr(pos, ',') + 2;
						bool constantDeclaration = endPos[0] == 'v' && endPos[1] >= '0' && endPos[1] <= '9';
						endPos = strchr(endPos, '\n');
						while (*--endPos != ')'); ++endPos; pos += 3;
						string depthBufferStatement(pos, endPos);
						searchPos = endPos - mOutput.data();
						char buf[512];
						if (!wposAvailable)
						{
							sprintf(buf, "float4 zpos4 = %s;\n"
								"float zTex = zpos4.%c;\n"
								"float zpos = %s;\n"
								"float wpos = 1.0 / zpos;\n", depthBufferStatement.c_str(), G->ZRepair_DepthTextureReg1, G->ZRepair_ZPosCalc1.c_str());
						}
						else
						{
							sprintf(buf, "zpos4 = %s;\n"
								"zTex = zpos4.%c;\n"
								"zpos = %s;\n"
								"wpos = 1.0 / zpos;\n", depthBufferStatement.c_str(), G->ZRepair_DepthTextureReg1, G->ZRepair_ZPosCalc1.c_str());
						}
						if (constantDeclaration && !wposAvailable)
						{
							// Copy depth texture usage to top.
							//mCodeStartPos = mOutput.insert(mOutput.begin() + mCodeStartPos, buf, buf + strlen(buf)) - mOutput.begin();
							vector<char>::iterator iter = mOutput.insert(mOutput.begin() + mCodeStartPos, buf, buf + strlen(buf));
							mCodeStartPos = iter - mOutput.begin();
							mCodeStartPos += strlen(buf);
						}
						else if (!wposAvailable)
						{
							// Leave declaration where it is.
							while (*pos != '\n') --pos;
							//mCodeStartPos = mOutput.insert(mOutput.begin() + (pos + 1 - mOutput.data()), buf, buf + strlen(buf)) - mOutput.begin();
							vector<char>::iterator iter = mOutput.insert(mOutput.begin() + (pos + 1 - mOutput.data()), buf, buf + strlen(buf));
							mCodeStartPos = iter - mOutput.begin();
							mCodeStartPos += strlen(buf);
						}
						else
						{
							while (*pos != '\n') --pos;
							mOutput.insert(mOutput.begin() + (pos + 1 - mOutput.data()), buf, buf + strlen(buf));
						}
						searchPos += strlen(buf);
						wposAvailable = true;
						pos = strstr(mOutput.data() + searchPos, op1);
					}
					mOutput.pop_back();
				}
			}
			if (!wposAvailable)
			{
				for (depthTexture = mTextureNames.begin(); depthTexture != mTextureNames.end(); ++depthTexture)
				{
					if (depthTexture->second == G->ZRepair_DepthTexture2)
						break;
				}
				if (depthTexture != mTextureNames.end())
				{
					long found = 0;
					for (CBufferData::iterator i = mCBufferData.begin(); i != mCBufferData.end(); ++i)
						for (unsigned int j = 0; j < G->ZRepair_Dependencies2.size(); ++j)
							if (i->second.Name == G->ZRepair_Dependencies2[j])
								found |= 1 << j;
					if (!G->ZRepair_Dependencies2.size() || found == (1 << G->ZRepair_Dependencies2.size()) - 1)
					{
						mOutput.push_back(0);
						// Search depth texture usage.
						sprintf(op1, " = %s.Sample", G->ZRepair_DepthTexture2.c_str());
						char *pos = strstr(mOutput.data(), op1);
						if (pos)
						{
							char *bpos = pos;
							while (*--bpos != ' ');
							string regName(bpos + 1, pos);
							// constant expression?
							char *endPos = strchr(pos, ',') + 2;
							bool constantDeclaration = endPos[0] == 'v' && endPos[1] >= '0' && endPos[1] <= '9';
							endPos = strchr(endPos, '\n');
							while (*--endPos != ')'); ++endPos; pos += 3;
							string depthBufferStatement(pos, endPos);
							vector<char>::iterator wpos = mOutput.begin();
							wpos = mOutput.erase(wpos + (pos - mOutput.data()), wpos + (endPos - mOutput.data()));
							const char ZPOS_REG[] = "zpos4";
							wpos = mOutput.insert(wpos, ZPOS_REG, ZPOS_REG + strlen(ZPOS_REG));
							char buf[256];
							sprintf(buf, "float4 zpos4 = %s;\n"
								"float zTex = zpos4.%c;\n"
								"float zpos = %s;\n"
								"float wpos = 1.0 / zpos;\n", depthBufferStatement.c_str(), G->ZRepair_DepthTextureReg2, G->ZRepair_ZPosCalc2.c_str());

							// There are a whole series of fixes to the statements that are doing mOutput.insert() - mOutput.begin();
							// We would get a series of Asserts (vector mismatch), but only rarely, usually at starting a new game in AC3.  
							// The problem appers to be that mOutput.begin() was being calculated BEFORE the mOutput.insert(), which seems to
							// be the compiler optimizing.
							// The problem seems to be that the Insert could move the mOutput array altogether, and because the funny use of
							// vector<char> the vector winds up being closeset to a char* pointer.  With the pointer moved, the saved off
							// mOutput.begin() was invalid and would cause the debug Assert.
							// By calculating that AFTER the insert has finished, we can avoid this rare buffer movement.
							// I fixed every instance I could find of this insert-begin, not just the one that crashed.
							// Previous code left as example of expected behavior, and documentation for where changes happened.
							// It took two days to figure out, it's worth some comments.

							if (constantDeclaration)
							{
								// Copy depth texture usage to top.
								//mCodeStartPos = mOutput.insert(mOutput.begin() + mCodeStartPos, buf, buf + strlen(buf)) - mOutput.begin();
								vector<char>::iterator iter = mOutput.insert(mOutput.begin() + mCodeStartPos, buf, buf + strlen(buf));
								mCodeStartPos = iter - mOutput.begin();
								mCodeStartPos += strlen(buf);
							}
							else
							{
								// Leave declaration where it is.
								while (*wpos != '\n') --wpos;
								//mCodeStartPos = mOutput.insert(wpos + 1, buf, buf + strlen(buf)) - mOutput.begin();
								vector<char>::iterator iter = mOutput.insert(wpos + 1, buf, buf + strlen(buf));
								mCodeStartPos = iter - mOutput.begin();
								mCodeStartPos += strlen(buf);
							}
							wposAvailable = true;
						}
						mOutput.pop_back();
					}
				}
			}

			// Search for position texture.
			if (!wposAvailable)
			{
				map<int, string>::iterator positionTexture;
				for (positionTexture = mTextureNames.begin(); positionTexture != mTextureNames.end(); ++positionTexture)
				{
					if (positionTexture->second == G->ZRepair_PositionTexture)
						break;
				}
				if (positionTexture != mTextureNames.end())
				{
					mOutput.push_back(0);
					// Search position texture usage.
					sprintf(op1, " = %s.Sample", G->ZRepair_PositionTexture.c_str());
					char *pos = strstr(mOutput.data(), op1);
					if (pos)
					{
						char *bpos = pos;
						while (*--bpos != ' ');
						char buf[512];
						memcpy(buf, bpos + 1, pos - (bpos + 1));
						buf[pos - (bpos + 1)] = 0;
						applySwizzle(".xyz", buf);
						char calcStatement[256];
						sprintf(calcStatement, G->ZRepair_WorldPosCalc.c_str(), buf);
						sprintf(buf, "\nfloat3 worldPos = %s;"
							"\nfloat zpos = worldPos.z;"
							"\nfloat wpos = 1.0 / zpos;", calcStatement);
						pos = strchr(pos, '\n');

						//mCodeStartPos = mOutput.insert(mOutput.begin() + (pos - mOutput.data()), buf, buf + strlen(buf)) - mOutput.begin();
						vector<char>::iterator iter = mOutput.insert(mOutput.begin() + (pos - mOutput.data()), buf, buf + strlen(buf));
						mCodeStartPos = iter - mOutput.begin();
						mCodeStartPos += strlen(buf);
						wposAvailable = true;
					}
					mOutput.pop_back();
				}
			}

			// Add depth texture, as a last resort, but only if it's specified in d3dx.ini
			if (!wposAvailable && G->ZRepair_DepthBuffer)
			{
				const char *INJECT_HEADER = "float4 zpos4 = InjectedDepthTexture.Load((int3) injectedScreenPos.xyz);\n"
					"float zpos = zpos4.x - 1;\n"
					"float wpos = 1.0 / zpos;\n";
				// Copy depth texture usage to top.
				//mCodeStartPos = mOutput.insert(mOutput.begin() + mCodeStartPos, INJECT_HEADER, INJECT_HEADER + strlen(INJECT_HEADER)) - mOutput.begin();
				vector<char>::iterator iter = mOutput.insert(mOutput.begin() + mCodeStartPos, INJECT_HEADER, INJECT_HEADER + strlen(INJECT_HEADER));
				mCodeStartPos = iter - mOutput.begin();
				mCodeStartPos += strlen(INJECT_HEADER);

				// Add screen position parameter.
				char *pos = strstr(mOutput.data(), "void main(");

				// This section appeared to back up the pos pointer too far, and write the injection
				// text into the header instead of the var block.  It looks to me like this was intended
				// to be a while loop, and accidentally worked.

				// It seems to me that ALL output variables will start with SV_, so there is no point
				// in doing both 'out' and SV_.
				// There will always be at least one output parameter of SV_*
				// This is heavily modified from what it was.

				// This is now inserted as the first parameter, because any later can generate
				// an error in some shaders complaining that user SV vars must come before system SV vars.
				// It seems to be fine, if not exactly correct, to have it as first parameter.

				while (*++pos != '\n');
				assert(pos != NULL);

				const char *PARAM_HEADER = "\nfloat4 injectedScreenPos : SV_Position,";
				mOutput.insert(mOutput.begin() + (pos - mOutput.data()), PARAM_HEADER, PARAM_HEADER + strlen(PARAM_HEADER));
				mCodeStartPos += strlen(PARAM_HEADER);
				wposAvailable = true;
			}

			if (wposAvailable && G->InvTransforms.size())
			{
				CBufferData::iterator keyFind;
				for (keyFind = mCBufferData.begin(); keyFind != mCBufferData.end(); ++keyFind)
				{
					bool found = false;
					for (vector<string>::iterator j = G->InvTransforms.begin(); j != G->InvTransforms.end(); ++j)
						if (keyFind->second.Name == *j)
							found = true;
					if (found) break;
					if (!G->ObjectPos_ID1.empty() && keyFind->second.Name.find(G->ObjectPos_ID1) != string::npos)
						break;
					if (!G->ObjectPos_ID2.empty() && keyFind->second.Name.find(G->ObjectPos_ID2) != string::npos)
						break;
					if (!G->MatrixPos_ID1.empty() && keyFind->second.Name == G->MatrixPos_ID1)
						break;
				}
				if (keyFind != mCBufferData.end())
				{
					mOutput.push_back(0);
					if (!stereoParamsWritten)
					{
						if (mOutput[mCodeStartPos] != '\n') --mCodeStartPos;
						//mCodeStartPos = mOutput.insert(mOutput.begin() + mCodeStartPos, StereoDecl, StereoDecl + strlen(StereoDecl)) - mOutput.begin();
						vector<char>::iterator iter = mOutput.insert(mOutput.begin() + mCodeStartPos, StereoDecl, StereoDecl + strlen(StereoDecl));
						mCodeStartPos = iter - mOutput.begin();
						mCodeStartPos += strlen(StereoDecl);
						stereoParamsWritten = true;
					}

					for (vector<string>::iterator invT = G->InvTransforms.begin(); invT != G->InvTransforms.end(); ++invT)
					{
						char buf[128];
						sprintf(buf, " %s._m00", invT->c_str());
						char *pos = strstr(mOutput.data(), buf);
						if (pos)
						{
							pos += strlen(buf);
							char *mpos = pos;
							while (*mpos != '*' && *mpos != '\n') ++mpos;
							if (*mpos == '*')
							{
								char *bpos = mpos + 2;
								while (*bpos != ' ' && *bpos != ';') ++bpos;
								string regName(mpos + 2, bpos);
								size_t dotPos = regName.rfind('.');
								if (dotPos >= 0) regName = regName.substr(0, dotPos + 2);
								while (*mpos != '\n') --mpos;
								sprintf(buf, "\n%s -= separation * (wpos - convergence);", regName.c_str());
								mOutput.insert(mOutput.begin() + (mpos - mOutput.data()), buf, buf + strlen(buf));
								mPatched = true;
							}
							else
							{
								mpos = pos;
								while (*mpos != '(' && *mpos != '\n') --mpos;
								if (!strncmp(mpos - 3, "dot(", 4))
								{
									char *bpos = mpos + 1;
									while (*bpos != ' ' && *bpos != ',' && *bpos != ';') ++bpos;
									string regName(mpos + 1, bpos);
									size_t dotPos = regName.rfind('.');
									if (dotPos >= 0) regName = regName.substr(0, dotPos + 2);
									while (*mpos != '\n') --mpos;
									sprintf(buf, "\n%s -= separation * (wpos - convergence);", regName.c_str());
									mOutput.insert(mOutput.begin() + (mpos - mOutput.data()), buf, buf + strlen(buf));
									mPatched = true;
								}
							}
						}
					}
					bool parameterWritten = false;
					const char *ParamPos1 = "SV_Position0,";
					const char *ParamPos2 = "\n  out ";
					const char *NewParam = "\nfloat3 viewDirection : TEXCOORD31,";

					if (!G->ObjectPos_ID1.empty())
					{
						size_t offset = strstr(mOutput.data(), "void main(") - mOutput.data();	// pointer difference, but only used as offset.
						while (offset < mOutput.size())
						{
							char *pos = strstr(mOutput.data() + offset, G->ObjectPos_ID1.c_str());
							if (!pos) break;
							pos += G->ObjectPos_ID1.length();
							offset = pos - mOutput.data();
							if (*pos == '[') pos = strchr(pos, ']') + 1;
							if ((pos[1] == 'x' || pos[1] == 'y' || pos[1] == 'z') &&
								(pos[2] == 'x' || pos[2] == 'y' || pos[2] == 'z') &&
								(pos[3] == 'x' || pos[3] == 'y' || pos[3] == 'z'))
							{
								char *lightPosDecl = pos + 1;
								while (*--pos != '=');
								char *bpos = pos;
								while (*--bpos != '\n');
								size_t size = (pos - 1) - (bpos + 3);
								memcpy(op1, bpos + 3, size);
								op1[size] = 0;

								strcpy(op2, op1); applySwizzle(".x", op2);
								strcpy(op3, op1); applySwizzle(".y", op3);
								strcpy(op4, op1); applySwizzle(".z", op4);
								char buf[512];
								if (G->ObjectPos_MUL1.empty())
									G->ObjectPos_MUL1 = string("1,1,1");
								sprintf(buf, "\nfloat3 stereoPos%dMul = float3(%s);"
									"\n%s += viewDirection.%c * separation * (wpos - convergence) * stereoPos%dMul.x;"
									"\n%s += viewDirection.%c * separation * (wpos - convergence) * stereoPos%dMul.y;"
									"\n%s += viewDirection.%c * separation * (wpos - convergence) * stereoPos%dMul.z;",
									uuidVar, G->ObjectPos_MUL1.c_str(),
									op2, lightPosDecl[0], uuidVar,
									op3, lightPosDecl[1], uuidVar,
									op4, lightPosDecl[2], uuidVar);
								++uuidVar;
								pos = strchr(pos, '\n');
								mOutput.insert(mOutput.begin() + (pos - mOutput.data()), buf, buf + strlen(buf));
								offset += strlen(buf);
								mPatched = true;
								if (!parameterWritten)
								{
									char *posParam1 = strstr(mOutput.data(), ParamPos1);
									char *posParam2 = strstr(mOutput.data(), ParamPos2);
									char *posParam = posParam1 ? posParam1 : posParam2;
									while (*posParam != '\n') --posParam;
									mOutput.insert(mOutput.begin() + (posParam - mOutput.data()), NewParam, NewParam + strlen(NewParam));
									offset += strlen(NewParam);
									parameterWritten = true;
								}
							}
						}
					}

					if (!G->ObjectPos_ID2.empty())
					{
						size_t offset = strstr(mOutput.data(), "void main(") - mOutput.data();	// pointer difference, but only used as offset.
						while (offset < mOutput.size())
						{
							char *pos = strstr(mOutput.data() + offset, G->ObjectPos_ID2.c_str());
							if (!pos) break;
							pos += G->ObjectPos_ID2.length();
							offset = pos - mOutput.data();
							if (*pos == '[') pos = strchr(pos, ']') + 1;
							if ((pos[1] == 'x' || pos[1] == 'y' || pos[1] == 'z') &&
								(pos[2] == 'x' || pos[2] == 'y' || pos[2] == 'z') &&
								(pos[3] == 'x' || pos[3] == 'y' || pos[3] == 'z'))
							{
								char *spotPosDecl = pos + 1;
								while (*--pos != '=');
								char *bpos = pos;
								while (*--bpos != '\n');
								size_t size = (pos - 1) - (bpos + 3);
								memcpy(op1, bpos + 3, size);
								op1[size] = 0;

								strcpy(op2, op1); applySwizzle(".x", op2);
								strcpy(op3, op1); applySwizzle(".y", op3);
								strcpy(op4, op1); applySwizzle(".z", op4);
								char buf[512];
								if (G->ObjectPos_MUL2.empty())
									G->ObjectPos_MUL2 = string("1,1,1");
								sprintf(buf, "\nfloat3 stereoPos%dMul = float3(%s);"
									"\n%s += viewDirection.%c * separation * (wpos - convergence) * stereoPos%dMul.x;"
									"\n%s += viewDirection.%c * separation * (wpos - convergence) * stereoPos%dMul.y;"
									"\n%s += viewDirection.%c * separation * (wpos - convergence) * stereoPos%dMul.z;",
									uuidVar, G->ObjectPos_MUL2.c_str(),
									op2, spotPosDecl[0], uuidVar,
									op3, spotPosDecl[1], uuidVar,
									op4, spotPosDecl[2], uuidVar);
								++uuidVar;
								pos = strchr(pos, '\n');
								mOutput.insert(mOutput.begin() + (pos - mOutput.data()), buf, buf + strlen(buf));
								offset += strlen(buf);
								mPatched = true;
								if (!parameterWritten)
								{
									char *posParam1 = strstr(mOutput.data(), ParamPos1);
									char *posParam2 = strstr(mOutput.data(), ParamPos2);
									char *posParam = posParam1 ? posParam1 : posParam2;
									while (*posParam != '\n') --posParam;
									mOutput.insert(mOutput.begin() + (posParam - mOutput.data()), NewParam, NewParam + strlen(NewParam));
									offset += strlen(NewParam);
									parameterWritten = true;
								}
							}
						}
					}

					if (!G->MatrixPos_ID1.empty())
					{
						string ShadowPos1 = G->MatrixPos_ID1 + "._m00_m10_m20_m30 * ";
						string ShadowPos2 = G->MatrixPos_ID1 + "._m01_m11_m21_m31 * ";
						string ShadowPos3 = G->MatrixPos_ID1 + "._m02_m12_m22_m32 * ";
						char *pos1 = strstr(mOutput.data(), ShadowPos1.c_str());
						char *pos2 = strstr(mOutput.data(), ShadowPos2.c_str());
						char *pos3 = strstr(mOutput.data(), ShadowPos3.c_str());
						if (pos1 && pos2 && pos3)
						{
							string regName1(pos1 + ShadowPos1.length(), strchr(pos1 + ShadowPos1.length(), '.') + 2);
							string regName2(pos2 + ShadowPos2.length(), strchr(pos2 + ShadowPos2.length(), '.') + 2);
							string regName3(pos3 + ShadowPos3.length(), strchr(pos3 + ShadowPos3.length(), '.') + 2);
							char *pos = std::min(std::min(pos1, pos2), pos3);
							while (*--pos != '\n');
							char buf[512];
							if (G->MatrixPos_MUL1.empty())
								G->MatrixPos_MUL1 = string("1,1,1");
							_snprintf_s(buf, 512, 512, "\nfloat3 stereoMat%dMul = float3(%s);"
								"\n%s -= viewDirection.x * separation * (wpos - convergence) * stereoMat%dMul.x;"
								"\n%s -= viewDirection.y * separation * (wpos - convergence) * stereoMat%dMul.y;"
								"\n%s -= viewDirection.z * separation * (wpos - convergence) * stereoMat%dMul.z;",
								uuidVar, G->MatrixPos_MUL1.c_str(),
								regName1.c_str(), uuidVar,
								regName2.c_str(), uuidVar,
								regName3.c_str(), uuidVar);
							++uuidVar;
							mOutput.insert(mOutput.begin() + (pos - mOutput.data()), buf, buf + strlen(buf));
							mPatched = true;

							if (!parameterWritten)
							{
								char *posParam1 = strstr(mOutput.data(), ParamPos1);
								char *posParam2 = strstr(mOutput.data(), ParamPos2);
								char *posParam = posParam1 ? posParam1 : posParam2;
								if (posParam != NULL)
								{
									while (*posParam != '\n') --posParam;
									mOutput.insert(mOutput.begin() + (posParam - mOutput.data()), NewParam, NewParam + strlen(NewParam));
									parameterWritten = true;
								}
							}
						}
					}

					mOutput.pop_back();
				}
			}

		}
	}

	// Common routine for handling the no header info case for declarations.
	// This is grim, because we add the '4' to the format by default, as we
	// cannot determine the actual size of a declaration without reflection data.
	// It will mostly work, but generate hand-fix errors at times.
	void CreateRawFormat(string texType, int bufIndex, bool uav = false, int samples = 0, bool scalar = false)
	{
		string name = (uav ? "u" : "t") + to_string(bufIndex);
		string type = uav ? (strstr(statement, "_rov") ? "RasterizerOrdered" : "RW") : "";
		if (uav && strstr(statement, "_glc")) type = "globallycoherent " + type;
		type += texType;
		if (texType != "ByteAddressBuffer")
		{
			char format[16];
			if (sscanf_s(op1, "(%15[^,]", format, UCOUNTOF(format)) != 1)	// Match first xx of (xx,xx,xx,xx)
			{
				logDecompileError("Error parsing resource format: " + string(op1));
				return;
			}
			string form4 = resourceFormat(format) + (scalar ? "" : "4");	// Grim. Known to fail sometimes.
			type += "<" + form4 + (samples > 0 ? "," + to_string(samples) : "") + ">";
		}

		(uav ? mUAVNames : mTextureNames)[bufIndex] = name;
		(uav ? mUAVType : mTextureType)[bufIndex] = type;
		string declaration = type + " " + name + " : register(" + name + ");\n\n";
		mOutput.insert(mOutput.begin(), declaration.begin(), declaration.end());
		mCodeStartPos += declaration.size();
	}

	static string addExpr(const string &lhs, const string &rhs)
	{
		if (rhs.size() >= 2 && rhs[0] == '-')
		{
			int depth = 0;
			bool singleTerm = true;
			for (size_t i = 1; i < rhs.size(); ++i)
			{
				char ch = rhs[i];
				if (ch == '(' || ch == '[') ++depth;
				else if (ch == ')' || ch == ']') --depth;
				else if (depth == 0 && (ch == '+' || ch == '-')) { singleTerm = false; break; }
			}
			if (singleTerm) return lhs + " - " + rhs.substr(1);
		}
		return lhs + " + " + rhs;
	}

	// FXC can flush an integer payload held in a float temporary to zero when
	// merging two branches. Track per-(register, lane) value kind and liveness so
	// only lanes with raw/integer payloads live across merges are promoted to uint.
	// Partial registers keep float4 rN for float lanes and uint4 uN for word lanes.
	set<string> nativeUintInputs;
	vector<uint8_t> wordTempTable; // 4-bit lane mask per register: 0=float, 0xF=all uint, else split rN/uN
	bool hasWordTemps = false;
	map<uint32_t, OPERAND_MIN_PRECISION> minFloatTemps;
	vector<bool> movcNeedsBits;
	vector<uint8_t> fusedCmpNext;
	string mPendingCmp;
	size_t mPendingCmpInst = SIZE_MAX;
	size_t currentInstIndex = 0;

	static bool isMinPrecFloat(OPERAND_MIN_PRECISION p)
	{
		return p == OPERAND_MIN_PRECISION_FLOAT_16 || p == OPERAND_MIN_PRECISION_FLOAT_2_8;
	}

	static bool isMinPrecInt(OPERAND_MIN_PRECISION p)
	{
		return p == OPERAND_MIN_PRECISION_SINT_16 || p == OPERAND_MIN_PRECISION_UINT_16;
	}

	static string minPrecType(OPERAND_MIN_PRECISION p, const string &width)
	{
		switch (p)
		{
			case OPERAND_MIN_PRECISION_FLOAT_16: return "min16float" + width;
			case OPERAND_MIN_PRECISION_FLOAT_2_8: return "min10float" + width;
			case OPERAND_MIN_PRECISION_SINT_16: return "min16int" + width;
			case OPERAND_MIN_PRECISION_UINT_16: return "min16uint" + width;
			default: return "";
		}
	}

	bool isPureMinFloatTemp(const Operand &op, OPERAND_MIN_PRECISION prec) const
	{
		if (op.eType != OPERAND_TYPE_TEMP) return false;
		auto it = minFloatTemps.find(op.ui32RegisterNumber);
		return it != minFloatTemps.end() && it->second == prec;
	}

	string wrapMinPrec(const string &expr, const Operand &op, OPERAND_MIN_PRECISION prec, const string &width) const
	{
		if (prec == OPERAND_MIN_PRECISION_DEFAULT || isPureMinFloatTemp(op, prec)) return expr;
		const string cast = "(" + minPrecType(prec, width) + ")";
		if (expr.size() >= 6 && expr.compare(0, 5, "-abs(") == 0 && expr.back() == ')')
			return "-abs(" + cast + "(" + expr.substr(5, expr.size() - 6) + "))";
		if (expr.size() >= 5 && expr.compare(0, 4, "abs(") == 0 && expr.back() == ')')
			return "abs(" + cast + "(" + expr.substr(4, expr.size() - 5) + "))";
		if (!expr.empty() && expr[0] == '-')
			return "-" + cast + "(" + expr.substr(1) + ")";
		return cast + "(" + expr + ")";
	}

	string wrapMinPrecInt(const string &expr, const Operand &op, OPERAND_MIN_PRECISION prec, const string &width) const
	{
		return wrapMinPrec(expr, op, prec, width);
	}

	uint8_t wordLaneMask(unsigned reg) const
	{
		return reg < wordTempTable.size() ? wordTempTable[reg] : 0u;
	}

	bool isWordTemp(unsigned reg) const
	{
		return wordLaneMask(reg) != 0;
	}

	void markWordTemp(unsigned reg, uint8_t laneMask = 0xFu)
	{
		laneMask &= 0xFu;
		if (!laneMask) return;
		if (reg >= wordTempTable.size()) wordTempTable.resize(reg + 1, 0);
		if ((wordTempTable[reg] & laneMask) != laneMask)
		{
			wordTempTable[reg] |= laneMask;
			hasWordTemps = true;
		}
	}

	static uint8_t swizzleLaneMask(const char *swiz, size_t len)
	{
		uint8_t m = 0;
		for (size_t k = 0; k < len; ++k)
		{
			switch (swiz[k])
			{
				case 'x': m |= 1u; break;
				case 'y': m |= 2u; break;
				case 'z': m |= 4u; break;
				case 'w': m |= 8u; break;
			}
		}
		return m;
	}

	static bool isCmpOpcode(OPCODE_TYPE op)
	{
		switch (op)
		{
			case OPCODE_EQ: case OPCODE_NE: case OPCODE_LT: case OPCODE_GE:
			case OPCODE_IEQ: case OPCODE_INE: case OPCODE_ILT: case OPCODE_IGE:
			case OPCODE_ULT: case OPCODE_UGE:
				return true;
			default:
				return false;
		}
	}

	bool isNativeUintInput(const string &expr) const
	{
		size_t start = expr.find_first_not_of("-|");
		if (start == string::npos) return false;
		size_t end = expr.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_", start);
		return nativeUintInputs.count(expr.substr(start, end - start)) != 0;
	}

	static uint8_t destLaneMask(const Operand &op)
	{
		uint8_t mask = static_cast<uint8_t>(op.ui32CompMask & 0xFu);
		return mask ? mask : 0xFu;
	}

	static uint8_t srcLaneMask(const Operand &op, uint8_t dstMask)
	{
		if (op.iNumComponents == 1) return 1u;
		uint8_t used = 0;
		for (int b = 0; b < 4; ++b)
		{
			if (!(dstMask & (1u << b))) continue;
			if (op.eSelMode == OPERAND_4_COMPONENT_SELECT_1_MODE)
				used |= static_cast<uint8_t>(1u << (op.aui32Swizzle[0] & 3u));
			else if (op.eSelMode == OPERAND_4_COMPONENT_SWIZZLE_MODE)
				used |= static_cast<uint8_t>(1u << (op.aui32Swizzle[b] & 3u));
			else
				used |= static_cast<uint8_t>(1u << b);
		}
		return used ? used : 0xFu;
	}

	static bool immediateLaneIsRaw(const Operand &op, int lane)
	{
		if (lane < 0 || lane >= 4) return false;
		uint32_t bits = 0;
		memcpy(&bits, &op.afImmediates[lane], sizeof(bits));
		if ((bits & 0x007fffffu) && !(bits & 0x7f800000u)) return true;  // subnormal
		if (bits == 0x80000000u) return true;                             // -0.0 / sign mask
		if ((bits & 0x7f800000u) == 0x7f800000u) return true;             // Inf / NaN
		return false;
	}

	static bool varTypeContainsNonFloat(const ShaderVarType &type)
	{
		if (type.MemberCount > 0 && type.Members != nullptr)
		{
			for (uint32_t i = 0; i < type.MemberCount; ++i)
			{
				if (varTypeContainsNonFloat(type.Members[i])) return true;
			}
			return false;
		}
		return type.Type != SVT_FLOAT;
	}

	static bool isIntegerLikeOpcode(OPCODE_TYPE opcode)
	{
		switch (opcode)
		{
			case OPCODE_IADD: case OPCODE_IMAD: case OPCODE_UMAD:
			case OPCODE_IMIN: case OPCODE_IMAX: case OPCODE_UMIN: case OPCODE_UMAX:
			case OPCODE_IMUL: case OPCODE_UMUL: case OPCODE_UDIV: case OPCODE_INEG:
			case OPCODE_AND: case OPCODE_OR: case OPCODE_XOR: case OPCODE_NOT:
			case OPCODE_ISHL: case OPCODE_ISHR: case OPCODE_USHR:
			case OPCODE_UBFE: case OPCODE_IBFE: case OPCODE_BFI: case OPCODE_BFREV:
			case OPCODE_COUNTBITS: case OPCODE_FIRSTBIT_HI: case OPCODE_FIRSTBIT_LO: case OPCODE_FIRSTBIT_SHI:
			case OPCODE_MSAD: case OPCODE_CHECK_ACCESS_FULLY_MAPPED:
			case OPCODE_ITOF: case OPCODE_UTOF: case OPCODE_ITOD: case OPCODE_UTOD:
			case OPCODE_IEQ: case OPCODE_INE: case OPCODE_ILT: case OPCODE_IGE: case OPCODE_ULT: case OPCODE_UGE:
			case OPCODE_STORE_RAW: case OPCODE_STORE_STRUCTURED:
			case OPCODE_ATOMIC_AND: case OPCODE_ATOMIC_OR: case OPCODE_ATOMIC_XOR:
			case OPCODE_ATOMIC_CMP_STORE: case OPCODE_ATOMIC_IADD:
			case OPCODE_ATOMIC_IMAX: case OPCODE_ATOMIC_IMIN: case OPCODE_ATOMIC_UMAX: case OPCODE_ATOMIC_UMIN:
			case OPCODE_IMM_ATOMIC_ALLOC: case OPCODE_IMM_ATOMIC_CONSUME:
			case OPCODE_IMM_ATOMIC_IADD: case OPCODE_IMM_ATOMIC_AND: case OPCODE_IMM_ATOMIC_OR:
			case OPCODE_IMM_ATOMIC_XOR: case OPCODE_IMM_ATOMIC_EXCH: case OPCODE_IMM_ATOMIC_CMP_EXCH:
			case OPCODE_IMM_ATOMIC_IMAX: case OPCODE_IMM_ATOMIC_IMIN:
			case OPCODE_IMM_ATOMIC_UMAX: case OPCODE_IMM_ATOMIC_UMIN:
				return true;
			default:
				return false;
		}
	}

	static bool isAlwaysFloatOpcode(OPCODE_TYPE opcode)
	{
		switch (opcode)
		{
			case OPCODE_ADD: case OPCODE_MUL: case OPCODE_MAD: case OPCODE_DIV:
			case OPCODE_DP2: case OPCODE_DP3: case OPCODE_DP4:
			case OPCODE_RSQ: case OPCODE_SQRT: case OPCODE_LOG: case OPCODE_EXP:
			case OPCODE_FRC: case OPCODE_MIN: case OPCODE_MAX:
			case OPCODE_ROUND_NE: case OPCODE_ROUND_NI: case OPCODE_ROUND_PI: case OPCODE_ROUND_Z:
			case OPCODE_RCP: case OPCODE_SINCOS:
			case OPCODE_DERIV_RTX: case OPCODE_DERIV_RTY:
			case OPCODE_DERIV_RTX_COARSE: case OPCODE_DERIV_RTX_FINE:
			case OPCODE_DERIV_RTY_COARSE: case OPCODE_DERIV_RTY_FINE:
			case OPCODE_ITOF: case OPCODE_UTOF: case OPCODE_F16TOF32: case OPCODE_DTOF:
			case OPCODE_SAMPLE: case OPCODE_SAMPLE_C: case OPCODE_SAMPLE_C_LZ:
			case OPCODE_SAMPLE_L: case OPCODE_SAMPLE_D: case OPCODE_SAMPLE_B:
			case OPCODE_GATHER4: case OPCODE_GATHER4_C: case OPCODE_GATHER4_PO: case OPCODE_GATHER4_PO_C:
			case OPCODE_LOD:
			case OPCODE_EVAL_SAMPLE_INDEX: case OPCODE_EVAL_CENTROID: case OPCODE_EVAL_SNAPPED:
			case OPCODE_SAMPLE_POS:
				return true;
			default:
				return false;
		}
	}

	static bool isAlwaysRawOpcode(OPCODE_TYPE opcode)
	{
		switch (opcode)
		{
			case OPCODE_IADD: case OPCODE_IMAD: case OPCODE_UMAD:
			case OPCODE_IMIN: case OPCODE_IMAX: case OPCODE_UMIN: case OPCODE_UMAX:
			case OPCODE_IMUL: case OPCODE_UMUL: case OPCODE_UDIV: case OPCODE_INEG:
			case OPCODE_AND: case OPCODE_OR: case OPCODE_XOR: case OPCODE_NOT:
			case OPCODE_ISHL: case OPCODE_ISHR: case OPCODE_USHR:
			case OPCODE_FTOI: case OPCODE_FTOU:
			case OPCODE_UBFE: case OPCODE_IBFE: case OPCODE_BFI: case OPCODE_BFREV:
			case OPCODE_COUNTBITS: case OPCODE_FIRSTBIT_HI: case OPCODE_FIRSTBIT_LO: case OPCODE_FIRSTBIT_SHI:
			case OPCODE_F32TOF16: case OPCODE_MSAD: case OPCODE_CHECK_ACCESS_FULLY_MAPPED:
			case OPCODE_DADD: case OPCODE_DMUL: case OPCODE_DDIV: case OPCODE_DFMA: case OPCODE_DRCP:
			case OPCODE_DMAX: case OPCODE_DMIN: case OPCODE_DMOV: case OPCODE_DMOVC:
			case OPCODE_DEQ: case OPCODE_DGE: case OPCODE_DLT: case OPCODE_DNE:
			case OPCODE_DTOI: case OPCODE_DTOU: case OPCODE_FTOD: case OPCODE_ITOD: case OPCODE_UTOD:
			case OPCODE_EQ: case OPCODE_NE: case OPCODE_LT: case OPCODE_GE:
			case OPCODE_IEQ: case OPCODE_INE: case OPCODE_ILT: case OPCODE_IGE: case OPCODE_ULT: case OPCODE_UGE:
			case OPCODE_LD_RAW: case OPCODE_LD_STRUCTURED:
			case OPCODE_IMM_ATOMIC_ALLOC: case OPCODE_IMM_ATOMIC_CONSUME:
			case OPCODE_IMM_ATOMIC_IADD: case OPCODE_IMM_ATOMIC_AND: case OPCODE_IMM_ATOMIC_OR:
			case OPCODE_IMM_ATOMIC_XOR: case OPCODE_IMM_ATOMIC_EXCH: case OPCODE_IMM_ATOMIC_CMP_EXCH:
			case OPCODE_IMM_ATOMIC_IMAX: case OPCODE_IMM_ATOMIC_IMIN:
			case OPCODE_IMM_ATOMIC_UMAX: case OPCODE_IMM_ATOMIC_UMIN:
			case OPCODE_RESINFO: case OPCODE_BUFINFO:
			case OPCODE_UADDC: case OPCODE_USUBB:
				return true;
			default:
				return false;
		}
	}

	static bool isStatusSampleOpcode(OPCODE_TYPE opcode)
	{
		return opcode >= OPCODE_GATHER4_S && opcode <= OPCODE_SAMPLE_C_CL_S;
	}

	static bool isTwoDestOpcode(OPCODE_TYPE opcode)
	{
		if (isStatusSampleOpcode(opcode)) return true;
		switch (opcode)
		{
			case OPCODE_SINCOS: case OPCODE_IMUL: case OPCODE_UMUL: case OPCODE_UDIV:
			case OPCODE_UADDC: case OPCODE_USUBB: case OPCODE_SWAPC:
				return true;
			default:
				return false;
		}
	}

	static bool isNonWritingOpcode(OPCODE_TYPE opcode)
	{
		switch (opcode)
		{
			case OPCODE_CUSTOMDATA: case OPCODE_NOP:
			case OPCODE_IF: case OPCODE_ELSE: case OPCODE_ENDIF:
			case OPCODE_SWITCH: case OPCODE_CASE: case OPCODE_DEFAULT: case OPCODE_ENDSWITCH:
			case OPCODE_LOOP: case OPCODE_ENDLOOP:
			case OPCODE_BREAK: case OPCODE_BREAKC: case OPCODE_CONTINUE: case OPCODE_CONTINUEC:
			case OPCODE_RET: case OPCODE_RETC: case OPCODE_DISCARD:
			case OPCODE_ABORT: case OPCODE_DEBUG_BREAK:
			case OPCODE_CALL: case OPCODE_CALLC: case OPCODE_LABEL: case OPCODE_INTERFACE_CALL:
			case OPCODE_SYNC: case OPCODE_EMIT: case OPCODE_CUT: case OPCODE_EMITTHENCUT:
			case OPCODE_EMIT_STREAM: case OPCODE_CUT_STREAM: case OPCODE_EMITTHENCUT_STREAM:
			case OPCODE_STORE_UAV_TYPED: case OPCODE_STORE_RAW: case OPCODE_STORE_STRUCTURED:
			case OPCODE_ATOMIC_AND: case OPCODE_ATOMIC_OR: case OPCODE_ATOMIC_XOR:
			case OPCODE_ATOMIC_CMP_STORE: case OPCODE_ATOMIC_IADD:
			case OPCODE_ATOMIC_IMAX: case OPCODE_ATOMIC_IMIN: case OPCODE_ATOMIC_UMAX: case OPCODE_ATOMIC_UMIN:
				return true;
			default:
				return false;
		}
	}

	static void markOperandUsed(const Operand &op, uint8_t dstMask, uint8_t *usedRow, uint32_t numTemps)
	{
		if (op.eType == OPERAND_TYPE_TEMP && op.ui32RegisterNumber < numTemps)
			usedRow[op.ui32RegisterNumber] |= srcLaneMask(op, dstMask);
		for (int s = 0; s < MAX_SUB_OPERANDS; ++s)
		{
			if (op.psSubOperand[s] != nullptr)
				markOperandUsed(*op.psSubOperand[s], 0xFu, usedRow, numTemps);
		}
	}

	bool operandMayBeRaw(
		const Shader *shader,
		const Operand &op,
		uint8_t dstMask,
		const vector<uint8_t> &rawMask,
		const unordered_set<uint64_t> &intCbufferSlots) const
	{
		switch (op.eType)
		{
			case OPERAND_TYPE_TEMP:
				if (op.ui32RegisterNumber >= rawMask.size()) return true;
				return (rawMask[op.ui32RegisterNumber] & srcLaneMask(op, dstMask)) != 0;
			case OPERAND_TYPE_IMMEDIATE32:
			{
				if (op.iNumComponents == 1) return immediateLaneIsRaw(op, 0);
				for (int b = 0; b < 4; ++b)
				{
					if (!(dstMask & (1u << b))) continue;
					int lane = b;
					if (op.eSelMode == OPERAND_4_COMPONENT_SELECT_1_MODE)
						lane = static_cast<int>(op.aui32Swizzle[0] & 3u);
					else if (op.eSelMode == OPERAND_4_COMPONENT_SWIZZLE_MODE)
						lane = static_cast<int>(op.aui32Swizzle[b] & 3u);
					if (immediateLaneIsRaw(op, lane)) return true;
				}
				return false;
			}
			case OPERAND_TYPE_IMMEDIATE_CONSTANT_BUFFER:
				return mIntegerICB;
			case OPERAND_TYPE_INPUT_THREAD_ID:
			case OPERAND_TYPE_INPUT_THREAD_GROUP_ID:
			case OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP:
			case OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP_FLATTENED:
			case OPERAND_TYPE_INPUT_PRIMITIVEID:
			case OPERAND_TYPE_INPUT_GS_INSTANCE_ID:
			case OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID:
			case OPERAND_TYPE_INPUT_FORK_INSTANCE_ID:
			case OPERAND_TYPE_INPUT_JOIN_INSTANCE_ID:
			case OPERAND_TYPE_INPUT_COVERAGE_MASK:
			case OPERAND_TYPE_INNER_COVERAGE:
				return true;
			case OPERAND_TYPE_INPUT_PATCH_CONSTANT:
			{
				if (!shader || !shader->sInfo || !shader->sInfo->psPatchConstantSignatures) return false;
				const uint8_t readMask = srcLaneMask(op, dstMask);
				for (uint32_t s = 0; s < shader->sInfo->ui32NumPatchConstantSignatures; ++s)
				{
					const auto &sig = shader->sInfo->psPatchConstantSignatures[s];
					if (sig.ui32Register != op.ui32RegisterNumber) continue;
					if ((sig.ui32Mask & readMask) == 0) continue;
					if (sig.eComponentType != INOUT_COMPONENT_FLOAT32)
						return true;
				}
				return false;
			}
			case OPERAND_TYPE_INPUT:
			{
				if (!shader || !shader->sInfo || !shader->sInfo->psInputSignatures) return false;
				const uint8_t readMask = srcLaneMask(op, dstMask);
				for (uint32_t s = 0; s < shader->sInfo->ui32NumInputSignatures; ++s)
				{
					const auto &sig = shader->sInfo->psInputSignatures[s];
					if (sig.ui32Register != op.ui32RegisterNumber) continue;
					if ((sig.ui32Mask & readMask) == 0) continue;
					if (sig.eComponentType != INOUT_COMPONENT_FLOAT32 || sig.eSystemValueType == NAME_IS_FRONT_FACE)
						return true;
				}
				return false;
			}
			case OPERAND_TYPE_CONSTANT_BUFFER:
			{
				if (op.eIndexRep[1] != OPERAND_INDEX_IMMEDIATE32 || op.psSubOperand[1] != nullptr)
					return true;
				const uint64_t key = (static_cast<uint64_t>(op.aui32ArraySizes[0]) << 32) | op.aui32ArraySizes[1];
				return intCbufferSlots.count(key) != 0;
			}
			case OPERAND_TYPE_INDEXABLE_TEMP:
			case OPERAND_TYPE_THREAD_GROUP_SHARED_MEMORY:
			case OPERAND_TYPE_RESOURCE:
			case OPERAND_TYPE_UNORDERED_ACCESS_VIEW:
				return true;
			default:
				return false;
		}
	}

	bool isIntegerTextureOperand(const Instruction &inst) const
	{
		if (inst.ui32NumOperands < 1) return true;
		const Operand &resOp = inst.asOperands[inst.ui32NumOperands - 1];
		const bool uav = resOp.eType == OPERAND_TYPE_UNORDERED_ACCESS_VIEW;
		const auto &types = uav ? mUAVType : mTextureType;
		auto it = types.find(static_cast<int>(resOp.ui32RegisterNumber));
		if (it == types.end()) return true;
		return integerTexture(it->second);
	}

	void AnalyzeTempRegisters(const Shader *shader, const vector<Instruction> &code, const vector<Declaration> *decls = nullptr)
	{
		wordTempTable.clear();
		hasWordTemps = false;
		mIntegerIndexableTemps.clear();
		minFloatTemps.clear();
		movcNeedsBits.assign(code.size(), false);
		fusedCmpNext.assign(code.size(), 0);
		mPendingCmp.clear();
		mPendingCmpInst = SIZE_MAX;
		const size_t n = code.size();
		if (n == 0) return;

		uint32_t numTemps = 0;
		const auto &declList = decls ? *decls : shader->asPhase[MAIN_PHASE].ppsDecl[0];
		for (const auto &decl : declList)
		{
			if (decl.eOpcode == OPCODE_DCL_TEMPS && decl.value.ui32NumTemps > numTemps)
				numTemps = decl.value.ui32NumTemps;
		}
		auto growForOperand = [&](const Operand &op) {
			if (op.eType == OPERAND_TYPE_TEMP && op.ui32RegisterNumber + 1 > numTemps)
				numTemps = op.ui32RegisterNumber + 1;
			for (int s = 0; s < MAX_SUB_OPERANDS; ++s)
				if (op.psSubOperand[s] != nullptr && op.psSubOperand[s]->eType == OPERAND_TYPE_TEMP &&
					op.psSubOperand[s]->ui32RegisterNumber + 1 > numTemps)
					numTemps = op.psSubOperand[s]->ui32RegisterNumber + 1;
		};
		for (const auto &inst : code)
			for (uint32_t k = 0; k < inst.ui32NumOperands; ++k)
				growForOperand(inst.asOperands[k]);

		wordTempTable.assign(numTemps, 0);

		// Pre-scan cbuffer vec4 slots that hold integers/bools (via reflection or usage).
		unordered_set<uint64_t> intCbufferSlots;
		if (shader->sInfo && shader->sInfo->psResourceBindings && shader->sInfo->psConstantBuffers)
		{
			for (uint32_t b = 0; b < shader->sInfo->ui32NumResourceBindings; ++b)
			{
				const auto &rb = shader->sInfo->psResourceBindings[b];
				if (rb.eType != RTYPE_CBUFFER) continue;
				for (uint32_t c = 0; c < shader->sInfo->ui32NumConstantBuffers; ++c)
				{
					const auto &cb = shader->sInfo->psConstantBuffers[c];
					if (cb.Name != rb.Name) continue;
					for (const auto &var : cb.asVars)
					{
						if (!varTypeContainsNonFloat(var.sType) || var.ui32Size == 0) continue;
						const uint32_t firstVec = var.ui32StartOffset / 16u;
						const uint32_t lastVec = (var.ui32StartOffset + var.ui32Size - 1u) / 16u;
						for (uint32_t v = firstVec; v <= lastVec; ++v)
							intCbufferSlots.insert((static_cast<uint64_t>(rb.ui32BindPoint) << 32) | v);
					}
					break;
				}
			}
		}
		for (const auto &inst : code)
		{
			if (!isIntegerLikeOpcode(inst.eOpcode)) continue;
			for (uint32_t k = 0; k < inst.ui32NumOperands; ++k)
			{
				const Operand &op = inst.asOperands[k];
				if (op.eType == OPERAND_TYPE_CONSTANT_BUFFER && op.eIndexRep[1] == OPERAND_INDEX_IMMEDIATE32)
					intCbufferSlots.insert((static_cast<uint64_t>(op.aui32ArraySizes[0]) << 32) | op.aui32ArraySizes[1]);
			}
		}

		// Collect structured control-flow targets (for CFG liveness and forward merges).
		struct BlockInfo
		{
			OPCODE_TYPE kind = OPCODE_NOP;
			size_t start = 0;
			size_t elseIdx = n;
			size_t endIdx = n;
			bool hasDefault = false;
			vector<size_t> cases;
			vector<size_t> breaks;
			vector<size_t> continues;
		};
		vector<BlockInfo> blocks;
		vector<size_t> blockStack;
		vector<size_t> instBlock(n, n);
		vector<size_t> enclosingLoop(n, n);
		vector<size_t> loopStack;
		vector<size_t> breakTargetStack;
		for (size_t i = 0; i < n; ++i)
		{
			const auto op = code[i].eOpcode;
			if (!loopStack.empty()) enclosingLoop[i] = loopStack.back();
			if (op == OPCODE_IF || op == OPCODE_SWITCH || op == OPCODE_LOOP)
			{
				size_t id = blocks.size();
				blocks.push_back({ op, i, n, n, false, {}, {}, {} });
				instBlock[i] = id;
				blockStack.push_back(id);
				if (op == OPCODE_LOOP)
				{
					loopStack.push_back(id);
					breakTargetStack.push_back(id);
				}
				else if (op == OPCODE_SWITCH)
				{
					breakTargetStack.push_back(id);
				}
			}
			else if (op == OPCODE_ELSE && !blockStack.empty())
			{
				blocks[blockStack.back()].elseIdx = i;
				instBlock[i] = blockStack.back();
			}
			else if ((op == OPCODE_CASE || op == OPCODE_DEFAULT) && !blockStack.empty())
			{
				for (auto it = blockStack.rbegin(); it != blockStack.rend(); ++it)
				{
					if (blocks[*it].kind == OPCODE_SWITCH)
					{
						blocks[*it].cases.push_back(i);
						if (op == OPCODE_DEFAULT) blocks[*it].hasDefault = true;
						instBlock[i] = *it;
						break;
					}
				}
			}
			else if ((op == OPCODE_BREAK || op == OPCODE_BREAKC) && !breakTargetStack.empty())
			{
				blocks[breakTargetStack.back()].breaks.push_back(i);
				instBlock[i] = breakTargetStack.back();
			}
			else if ((op == OPCODE_CONTINUE || op == OPCODE_CONTINUEC) && !loopStack.empty())
			{
				blocks[loopStack.back()].continues.push_back(i);
				instBlock[i] = loopStack.back();
			}
			else if ((op == OPCODE_ENDIF || op == OPCODE_ENDSWITCH || op == OPCODE_ENDLOOP) && !blockStack.empty())
			{
				size_t id = blockStack.back();
				blocks[id].endIdx = i;
				instBlock[i] = id;
				blockStack.pop_back();
				if (op == OPCODE_ENDLOOP && !loopStack.empty())
				{
					loopStack.pop_back();
					breakTargetStack.pop_back();
				}
				else if (op == OPCODE_ENDSWITCH && !breakTargetStack.empty())
				{
					breakTargetStack.pop_back();
				}
			}
		}

		// Build CFG successor list.
		auto labelKey = [](const Operand &op) -> uint32_t {
			return (op.eType == OPERAND_TYPE_FUNCTION_BODY ? 0x80000000u : 0u) | op.ui32RegisterNumber;
		};
		unordered_map<uint32_t, size_t> labelIndex;
		for (size_t i = 0; i < n; ++i)
			if (code[i].eOpcode == OPCODE_LABEL && code[i].ui32NumOperands >= 1)
				labelIndex[labelKey(code[i].asOperands[0])] = i;
		vector<vector<size_t>> succ(n);
		for (size_t i = 0; i < n; ++i)
		{
			const auto op = code[i].eOpcode;
			const size_t next = i + 1;
			if (op == OPCODE_IF && instBlock[i] < blocks.size())
			{
				const auto &b = blocks[instBlock[i]];
				if (next < n) succ[i].push_back(next);
				if (b.elseIdx < n && b.elseIdx + 1 < n) succ[i].push_back(b.elseIdx + 1);
				else if (b.endIdx < n) succ[i].push_back(b.endIdx);
			}
			else if (op == OPCODE_ELSE && instBlock[i] < blocks.size())
			{
				const auto &b = blocks[instBlock[i]];
				if (b.endIdx < n) succ[i].push_back(b.endIdx);
			}
			else if (op == OPCODE_SWITCH && instBlock[i] < blocks.size())
			{
				const auto &b = blocks[instBlock[i]];
				for (size_t c : b.cases)
					if (c + 1 < n) succ[i].push_back(c + 1);
				if (!b.hasDefault && b.endIdx < n) succ[i].push_back(b.endIdx);
			}
			else if (op == OPCODE_ENDLOOP && instBlock[i] < blocks.size())
			{
				const auto &b = blocks[instBlock[i]];
				if (b.start + 1 < n) succ[i].push_back(b.start + 1);
				if (next < n) succ[i].push_back(next);
			}
			else if (op == OPCODE_BREAK && instBlock[i] < blocks.size())
			{
				const auto &b = blocks[instBlock[i]];
				if (b.endIdx + 1 < n) succ[i].push_back(b.endIdx + 1);
			}
			else if (op == OPCODE_BREAKC && instBlock[i] < blocks.size())
			{
				const auto &b = blocks[instBlock[i]];
				if (b.endIdx + 1 < n) succ[i].push_back(b.endIdx + 1);
				if (next < n) succ[i].push_back(next);
			}
			else if (op == OPCODE_CONTINUE && instBlock[i] < blocks.size())
			{
				const auto &b = blocks[instBlock[i]];
				if (b.start + 1 < n) succ[i].push_back(b.start + 1);
			}
			else if (op == OPCODE_CONTINUEC && instBlock[i] < blocks.size())
			{
				const auto &b = blocks[instBlock[i]];
				if (b.start + 1 < n) succ[i].push_back(b.start + 1);
				if (next < n) succ[i].push_back(next);
			}
			else if (op == OPCODE_CALL || op == OPCODE_CALLC)
			{
				const Operand &lblOp = code[i].asOperands[op == OPCODE_CALLC ? 1 : 0];
				auto lit = labelIndex.find(labelKey(lblOp));
				if (lit != labelIndex.end()) succ[i].push_back(lit->second);
				if (next < n) succ[i].push_back(next);
			}
			else if (op == OPCODE_INTERFACE_CALL && code[i].ui32NumOperands >= 1)
			{
				const uint32_t fpId = code[i].asOperands[0].aui32ArraySizes[0];
				const uint32_t methodIdx = code[i].ui32FuncIndexWithinInterface;
				auto fpIt = shader->funcPointer.find(static_cast<int>(fpId));
				if (fpIt != shader->funcPointer.end())
				{
					for (const auto &ftEntry : fpIt->second.aui32FuncTables)
					{
						auto ftIt = shader->funcTable.find(static_cast<int>(ftEntry.second));
						if (ftIt == shader->funcTable.end()) continue;
						auto fbIt = ftIt->second.aui32FuncBodies.find(static_cast<int>(methodIdx));
						if (fbIt == ftIt->second.aui32FuncBodies.end()) continue;
						auto lit = labelIndex.find(0x80000000u | fbIt->second);
						if (lit != labelIndex.end()) succ[i].push_back(lit->second);
					}
				}
				if (next < n) succ[i].push_back(next);
			}
			else if (op == OPCODE_RET)
			{
				// Unconditional terminal. OPCODE_DISCARD is conditional (discard_z/discard_nz) and falls through.
			}
			else
			{
				if (next < n) succ[i].push_back(next);
			}
		}

		// Compute per-instruction used and killed lane masks in flat contiguous buffers.
		const size_t stride = numTemps;
		vector<uint8_t> used(n * stride, 0);
		vector<uint8_t> killed(n * stride, 0);
		for (size_t i = 0; i < n; ++i)
		{
			const auto &inst = code[i];
			const auto op = inst.eOpcode;
			if (op == OPCODE_CUSTOMDATA || op == OPCODE_NOP) continue;
			uint8_t *usedRow = stride ? &used[i * stride] : nullptr;
			uint8_t *killedRow = stride ? &killed[i * stride] : nullptr;
			if (isNonWritingOpcode(op))
			{
				for (uint32_t k = 0; k < inst.ui32NumOperands; ++k)
					markOperandUsed(inst.asOperands[k], 0xFu, usedRow, numTemps);
				continue;
			}
			const uint32_t firstSrc = isTwoDestOpcode(op) ? 2u : 1u;
			uint8_t dmask = 0xFu;
			for (uint32_t d = 0; d < firstSrc && d < inst.ui32NumOperands; ++d)
			{
				const Operand &dst = inst.asOperands[d];
				if (dst.eType == OPERAND_TYPE_TEMP && dst.ui32RegisterNumber < numTemps)
				{
					const uint8_t m = destLaneMask(dst);
					killedRow[dst.ui32RegisterNumber] |= m;
					if (d == 0) dmask = m;
				}
				// Dynamic index inside destination operand (e.g., o[r0.x], x0[r0.x]) is a read.
				for (int s = 0; s < MAX_SUB_OPERANDS; ++s)
					if (dst.psSubOperand[s] != nullptr)
						markOperandUsed(*dst.psSubOperand[s], 0xFu, usedRow, numTemps);
			}
			if (op == OPCODE_DP2) dmask = 0x3u;
			else if (op == OPCODE_DP3) dmask = 0x7u;
			else if (op == OPCODE_DP4) dmask = 0xFu;
			for (uint32_t k = firstSrc; k < inst.ui32NumOperands; ++k)
			{
				markOperandUsed(inst.asOperands[k], dmask, usedRow, numTemps);
			}
		}

		// Backward liveness fixed point.
		vector<uint8_t> liveBefore(n * stride, 0);
		vector<uint8_t> liveAfter(n * stride, 0);
		bool liveChanged = stride > 0;
		for (int iter = 0; iter < 32 && liveChanged; ++iter)
		{
			liveChanged = false;
			for (size_t i = n; i-- > 0;)
			{
				const size_t rowOff = i * stride;
				uint8_t *afterRow = &liveAfter[rowOff];
				uint8_t *beforeRow = &liveBefore[rowOff];
				const uint8_t *killedRow = &killed[rowOff];
				const uint8_t *usedRow = &used[rowOff];
				for (size_t s : succ[i])
				{
					const uint8_t *succBefore = &liveBefore[s * stride];
					for (uint32_t r = 0; r < numTemps; ++r)
						afterRow[r] |= succBefore[r];
				}
				for (uint32_t r = 0; r < numTemps; ++r)
				{
					uint8_t nb = static_cast<uint8_t>((afterRow[r] & ~killedRow[r]) | usedRow[r]);
					if (nb != beforeRow[r])
					{
						beforeRow[r] = nb;
						liveChanged = true;
					}
				}
			}
		}

		// Forward value-kind pass (iterated until loop headers converge).
		struct RawCopyEdge
		{
			uint32_t dstReg;
			uint8_t dstMask;
			uint32_t srcReg;
			Operand srcOp;
		};
		vector<uint8_t> loopEntryRaw(blocks.size() * stride, 0);
		unordered_map<uint32_t, vector<uint8_t>> labelEntryRaw;
		vector<RawCopyEdge> rawCopyEdges;
		vector<uint8_t> merged(numTemps, 0);
		bool rawChanged = true;
		for (int iter = 0; iter < 16 && rawChanged; ++iter)
		{
			rawChanged = false;
			rawCopyEdges.clear();
			vector<uint8_t> rawMask(numTemps, 0);

			struct Frame
			{
				size_t blockId = 0;
				vector<uint8_t> entryRaw;
				vector<uint8_t> branchAccumRaw;
				vector<uint8_t> writtenRaw;
				bool hasElse = false;
				bool hasExit = false;
			};
			vector<Frame> stack;

			auto promoteMerge = [&](const vector<uint8_t> &mergedRaw, const vector<uint8_t> &writtenRaw, size_t atInst) {
				if (!stride) return;
				const uint8_t *afterRow = &liveAfter[atInst * stride];
				for (uint32_t r = 0; r < numTemps; ++r)
				{
					uint8_t m = static_cast<uint8_t>(mergedRaw[r] & afterRow[r] & writtenRaw[r]);
					if (m) markWordTemp(r, m);
				}
			};
			auto propagateWritten = [&](const vector<uint8_t> &childWritten) {
				if (!stack.empty())
				{
					for (uint32_t r = 0; r < numTemps; ++r)
						stack.back().writtenRaw[r] |= childWritten[r];
				}
			};

			for (size_t i = 0; i < n; ++i)
			{
				const auto &inst = code[i];
				const auto op = inst.eOpcode;

				if (op == OPCODE_IF || op == OPCODE_SWITCH || op == OPCODE_LOOP)
				{
					size_t id = instBlock[i];
					Frame f;
					f.blockId = id;
					f.entryRaw = rawMask;
					f.branchAccumRaw.assign(numTemps, 0);
					f.writtenRaw.assign(numTemps, 0);
					if (op == OPCODE_LOOP && id < blocks.size() && stride)
					{
						const uint8_t *loopRow = &loopEntryRaw[id * stride];
						for (uint32_t r = 0; r < numTemps; ++r)
							rawMask[r] |= loopRow[r];
						f.entryRaw = rawMask;
					}
					stack.push_back(std::move(f));
					continue;
				}
				if (op == OPCODE_ELSE && !stack.empty())
				{
					Frame &f = stack.back();
					f.hasElse = true;
					f.branchAccumRaw = rawMask;
					f.hasExit = true;
					rawMask = f.entryRaw;
					continue;
				}
				if ((op == OPCODE_CASE || op == OPCODE_DEFAULT) && !stack.empty())
				{
					for (auto it = stack.rbegin(); it != stack.rend(); ++it)
					{
						if (it->blockId < blocks.size() && blocks[it->blockId].kind == OPCODE_SWITCH)
						{
							rawMask = it->entryRaw;
							break;
						}
					}
					continue;
				}
				if ((op == OPCODE_BREAK || op == OPCODE_BREAKC) && !stack.empty())
				{
					for (auto it = stack.rbegin(); it != stack.rend(); ++it)
					{
						if (it->blockId < blocks.size() &&
							(blocks[it->blockId].kind == OPCODE_SWITCH || blocks[it->blockId].kind == OPCODE_LOOP))
						{
							for (uint32_t r = 0; r < numTemps; ++r)
								it->branchAccumRaw[r] |= rawMask[r];
							it->hasExit = true;
							break;
						}
					}
					continue;
				}
				if ((op == OPCODE_CONTINUE || op == OPCODE_CONTINUEC) && !stack.empty())
				{
					for (auto it = stack.rbegin(); it != stack.rend(); ++it)
					{
						if (it->blockId < blocks.size() && blocks[it->blockId].kind == OPCODE_LOOP && stride)
						{
							uint8_t *loopRow = &loopEntryRaw[it->blockId * stride];
							for (uint32_t r = 0; r < numTemps; ++r)
							{
								uint8_t next = static_cast<uint8_t>(loopRow[r] | rawMask[r]);
								if (next != loopRow[r])
								{
									loopRow[r] = next;
									rawChanged = true;
								}
							}
							break;
						}
					}
					continue;
				}
				if (op == OPCODE_ENDIF && !stack.empty())
				{
					Frame f = std::move(stack.back());
					stack.pop_back();
					for (uint32_t r = 0; r < numTemps; ++r)
						merged[r] = static_cast<uint8_t>(rawMask[r] | (f.hasElse ? f.branchAccumRaw[r] : f.entryRaw[r]));
					promoteMerge(merged, f.writtenRaw, i);
					rawMask = merged;
					propagateWritten(f.writtenRaw);
					continue;
				}
				if (op == OPCODE_ENDSWITCH && !stack.empty())
				{
					Frame f = std::move(stack.back());
					stack.pop_back();
					const bool hasDefault = f.blockId < blocks.size() && blocks[f.blockId].hasDefault;
					for (uint32_t r = 0; r < numTemps; ++r)
						merged[r] = static_cast<uint8_t>(rawMask[r] | (f.hasExit ? f.branchAccumRaw[r] : 0u) | (hasDefault ? 0u : f.entryRaw[r]));
					promoteMerge(merged, f.writtenRaw, i);
					rawMask = merged;
					propagateWritten(f.writtenRaw);
					continue;
				}
				if (op == OPCODE_ENDLOOP && !stack.empty())
				{
					Frame f = std::move(stack.back());
					stack.pop_back();
					if (f.blockId < blocks.size() && stride)
					{
						uint8_t *loopRow = &loopEntryRaw[f.blockId * stride];
						for (uint32_t r = 0; r < numTemps; ++r)
						{
							uint8_t next = static_cast<uint8_t>(loopRow[r] | rawMask[r]);
							if (next != loopRow[r])
							{
								loopRow[r] = next;
								rawChanged = true;
							}
						}
					}
					for (uint32_t r = 0; r < numTemps; ++r)
						merged[r] = static_cast<uint8_t>(rawMask[r] | f.entryRaw[r] | (f.hasExit ? f.branchAccumRaw[r] : 0u));
					if (stride)
					{
						const uint8_t *afterRow = &liveAfter[i * stride];
						const uint8_t *headerRow = (f.blockId < blocks.size() && blocks[f.blockId].start + 1 < n)
							? &liveBefore[(blocks[f.blockId].start + 1) * stride]
							: nullptr;
						for (uint32_t r = 0; r < numTemps; ++r)
						{
							uint8_t live = afterRow[r];
							if (headerRow) live |= headerRow[r];
							uint8_t m = static_cast<uint8_t>(merged[r] & f.writtenRaw[r] & live);
							if (m) markWordTemp(r, m);
						}
					}
					rawMask = merged;
					propagateWritten(f.writtenRaw);
					continue;
				}

				// Preserve FXC sign-mask workaround even outside branches.
				if (op == OPCODE_AND && inst.ui32NumOperands >= 3 && inst.asOperands[0].eType == OPERAND_TYPE_TEMP &&
					(hasSignMask(inst.asOperands[1]) || hasSignMask(inst.asOperands[2])))
				{
					markWordTemp(inst.asOperands[0].ui32RegisterNumber, destLaneMask(inst.asOperands[0]));
				}
				// Keep subnormal integer literals and interface this-pointer loads in uint temps so FXC cannot flush them.
				if (op == OPCODE_MOV && !inst.bSaturate && inst.ui32NumOperands >= 2 &&
					inst.asOperands[0].eType == OPERAND_TYPE_TEMP &&
					(hasSubnormalLiteral(inst.asOperands[1]) || inst.asOperands[1].eType == OPERAND_TYPE_THIS_POINTER))
				{
					markWordTemp(inst.asOperands[0].ui32RegisterNumber, destLaneMask(inst.asOperands[0]));
				}
				if (mHasSubroutines)
				{
					if (op == OPCODE_CALL || op == OPCODE_CALLC)
					{
						const Operand &lblOp = inst.asOperands[op == OPCODE_CALLC ? 1 : 0];
						auto &entry = labelEntryRaw[labelKey(lblOp)];
						if (entry.empty()) entry.assign(numTemps, 0);
						for (uint32_t r = 0; r < numTemps; ++r)
						{
							const uint8_t next = static_cast<uint8_t>(entry[r] | rawMask[r]);
							if (next != entry[r]) { entry[r] = next; rawChanged = true; }
							const uint8_t m = stride ? static_cast<uint8_t>(rawMask[r] & liveBefore[i * stride + r]) : rawMask[r];
							if (m) markWordTemp(r, m);
						}
					}
					else if (op == OPCODE_INTERFACE_CALL && inst.ui32NumOperands >= 1)
					{
						const uint32_t fpId = inst.asOperands[0].aui32ArraySizes[0];
						const uint32_t methodIdx = inst.ui32FuncIndexWithinInterface;
						auto fpIt = shader->funcPointer.find(static_cast<int>(fpId));
						if (fpIt != shader->funcPointer.end())
						{
							for (const auto &ftEntry : fpIt->second.aui32FuncTables)
							{
								auto ftIt = shader->funcTable.find(static_cast<int>(ftEntry.second));
								if (ftIt == shader->funcTable.end()) continue;
								auto fbIt = ftIt->second.aui32FuncBodies.find(static_cast<int>(methodIdx));
								if (fbIt == ftIt->second.aui32FuncBodies.end()) continue;
								auto &entry = labelEntryRaw[0x80000000u | fbIt->second];
								if (entry.empty()) entry.assign(numTemps, 0);
								for (uint32_t r = 0; r < numTemps; ++r)
								{
									const uint8_t next = static_cast<uint8_t>(entry[r] | rawMask[r]);
									if (next != entry[r]) { entry[r] = next; rawChanged = true; }
								}
							}
						}
						for (uint32_t r = 0; r < numTemps; ++r)
						{
							const uint8_t m = stride ? static_cast<uint8_t>(rawMask[r] & liveBefore[i * stride + r]) : rawMask[r];
							if (m) markWordTemp(r, m);
						}
					}
					else if (op == OPCODE_RET || op == OPCODE_RETC)
					{
						for (uint32_t r = 0; r < numTemps; ++r)
						{
							const uint8_t m = stride ? static_cast<uint8_t>(rawMask[r] & liveBefore[i * stride + r]) : rawMask[r];
							if (m) markWordTemp(r, m);
						}
					}
					else if (op == OPCODE_LABEL && inst.ui32NumOperands >= 1)
					{
						auto it = labelEntryRaw.find(labelKey(inst.asOperands[0]));
						if (it != labelEntryRaw.end()) rawMask = it->second;
						else rawMask.assign(numTemps, 0);
						continue;
					}
				}
				if (op == OPCODE_MOVC && !inst.bSaturate && inst.ui32NumOperands >= 4 &&
					inst.asOperands[0].eType == OPERAND_TYPE_TEMP &&
					(hasSubnormalLiteral(inst.asOperands[2]) || hasSubnormalLiteral(inst.asOperands[3])))
				{
					markWordTemp(inst.asOperands[0].ui32RegisterNumber, destLaneMask(inst.asOperands[0]));
				}
				if (isIntegerLikeOpcode(op))
				{
					for (uint32_t k = 0; k < inst.ui32NumOperands; ++k)
					{
						const Operand &src = inst.asOperands[k];
						if (src.eType == OPERAND_TYPE_INDEXABLE_TEMP && src.iIndexDims == 2)
							mIntegerIndexableTemps.insert(src.aui32ArraySizes[0]);
					}
				}
				if (!isNonWritingOpcode(op) && inst.ui32NumOperands >= 1)
				{
					const uint32_t firstSrcChk = isTwoDestOpcode(op) ? 2u : 1u;
					for (uint32_t d = 0; d < firstSrcChk && d < inst.ui32NumOperands; ++d)
					{
						const Operand &dst = inst.asOperands[d];
						if (dst.eType != OPERAND_TYPE_INDEXABLE_TEMP || dst.iIndexDims != 2) continue;
						const uint32_t xSlot = dst.aui32ArraySizes[0];
						if (isAlwaysRawOpcode(op))
							mIntegerIndexableTemps.insert(xSlot);
						else if (op == OPCODE_MOV && !inst.bSaturate && inst.ui32NumOperands >= 2)
						{
							const Operand &src = inst.asOperands[1];
							const uint8_t dm = destLaneMask(dst);
							if (hasSubnormalLiteral(src) || src.eType == OPERAND_TYPE_THIS_POINTER ||
								(src.eType == OPERAND_TYPE_TEMP && src.ui32RegisterNumber < rawMask.size() &&
									(srcLaneMask(src, dm) & rawMask[src.ui32RegisterNumber]) != 0) ||
								(src.eType != OPERAND_TYPE_INDEXABLE_TEMP && operandMayBeRaw(shader, src, dm, rawMask, intCbufferSlots)))
							{
								mIntegerIndexableTemps.insert(xSlot);
							}
						}
						else if (op == OPCODE_MOVC && !inst.bSaturate && inst.ui32NumOperands >= 4 &&
							(hasSubnormalLiteral(inst.asOperands[2]) || hasSubnormalLiteral(inst.asOperands[3])))
						{
							mIntegerIndexableTemps.insert(xSlot);
						}
					}
				}
				// Hull shader instance/control-point IDs are small integers (and compile-time constants inside [unroll]
				// fork/join loops). Keep temps holding them (or feeding HS dynamic array indices) in uint temps so FXC
				// cannot constant-fold them as subnormal floats to 0.
				if (shader->eShaderType == HULL_SHADER)
				{
					for (uint32_t k = 0; k < inst.ui32NumOperands; ++k)
					{
						const Operand &o = inst.asOperands[k];
						for (int s = 0; s < MAX_SUB_OPERANDS; ++s)
						{
							if (o.psSubOperand[s] != nullptr && o.psSubOperand[s]->eType == OPERAND_TYPE_TEMP &&
								o.psSubOperand[s]->ui32RegisterNumber < numTemps)
							{
								const uint32_t r = o.psSubOperand[s]->ui32RegisterNumber;
								const uint8_t sm = srcLaneMask(*o.psSubOperand[s], 0xFu);
								const uint8_t m = static_cast<uint8_t>(rawMask[r] & sm);
								if (m) markWordTemp(r, m);
							}
						}
					}
					if (!isNonWritingOpcode(op) && inst.ui32NumOperands >= 2)
					{
						const uint32_t firstSrcHs = isTwoDestOpcode(op) ? 2u : 1u;
						bool isIdOrRaw = isAlwaysRawOpcode(op);
						if (!isIdOrRaw)
						{
							for (uint32_t k = firstSrcHs; k < inst.ui32NumOperands; ++k)
							{
								const OPERAND_TYPE st = inst.asOperands[k].eType;
								if (st == OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID ||
									st == OPERAND_TYPE_INPUT_FORK_INSTANCE_ID ||
									st == OPERAND_TYPE_INPUT_JOIN_INSTANCE_ID)
								{
									isIdOrRaw = true;
									break;
								}
							}
						}
						if (isIdOrRaw)
						{
							for (uint32_t d = 0; d < firstSrcHs && d < inst.ui32NumOperands; ++d)
							{
								const Operand &dst = inst.asOperands[d];
								if (dst.eType == OPERAND_TYPE_TEMP && dst.ui32RegisterNumber < numTemps)
									markWordTemp(dst.ui32RegisterNumber, destLaneMask(dst));
							}
						}
					}
				}

				if (isNonWritingOpcode(op) || inst.ui32NumOperands == 0) continue;

				const uint32_t firstSrc = isTwoDestOpcode(op) ? 2u : 1u;
				auto setDstKind = [&](uint32_t dstIdx, bool isRaw) {
					if (dstIdx >= inst.ui32NumOperands) return;
					const Operand &dst = inst.asOperands[dstIdx];
					if (dst.eType != OPERAND_TYPE_TEMP || dst.ui32RegisterNumber >= numTemps) return;
					const uint8_t m = destLaneMask(dst);
					if (isRaw)
					{
						rawMask[dst.ui32RegisterNumber] |= m;
						for (auto &f : stack)
							f.writtenRaw[dst.ui32RegisterNumber] |= m;
					}
					else
					{
						rawMask[dst.ui32RegisterNumber] &= static_cast<uint8_t>(~m);
					}
				};

				if (inst.bSaturate || isAlwaysFloatOpcode(op))
				{
					for (uint32_t d = 0; d < firstSrc; ++d) setDstKind(d, false);
				}
				else if (isAlwaysRawOpcode(op))
				{
					for (uint32_t d = 0; d < firstSrc; ++d) setDstKind(d, true);
				}
				else if (op == OPCODE_LD || op == OPCODE_LD_MS || op == OPCODE_LD_UAV_TYPED)
				{
					setDstKind(0, isIntegerTextureOperand(inst));
				}
				else if (isStatusSampleOpcode(op))
				{
					bool rawVal = op == OPCODE_LD_RAW_S || op == OPCODE_LD_STRUCTURED_S ||
						((op == OPCODE_LD_S || op == OPCODE_LD_MS_S || op == OPCODE_LD_UAV_TYPED_S) && isIntegerTextureOperand(inst));
					setDstKind(0, rawVal);
					setDstKind(1, true);
				}
				else if (op == OPCODE_MOV && inst.ui32NumOperands >= 2)
				{
					const uint8_t dmask = destLaneMask(inst.asOperands[0]);
					bool raw = false;
					if (isMinPrecFloat(inst.asOperands[0].eMinPrecision))
						raw = false;
					else if (isMinPrecInt(inst.asOperands[0].eMinPrecision))
						raw = true;
					else
						raw = operandMayBeRaw(shader, inst.asOperands[1], dmask, rawMask, intCbufferSlots);
					if (raw && inst.asOperands[0].eType == OPERAND_TYPE_TEMP && inst.asOperands[1].eType == OPERAND_TYPE_TEMP)
						rawCopyEdges.push_back({ inst.asOperands[0].ui32RegisterNumber, dmask, inst.asOperands[1].ui32RegisterNumber, inst.asOperands[1] });
					setDstKind(0, raw);
				}
				else if (op == OPCODE_MOVC && inst.ui32NumOperands >= 4)
				{
					const uint8_t dmask = destLaneMask(inst.asOperands[0]);
					const bool raw2 = operandMayBeRaw(shader, inst.asOperands[2], dmask, rawMask, intCbufferSlots);
					const bool raw3 = operandMayBeRaw(shader, inst.asOperands[3], dmask, rawMask, intCbufferSlots);
					if (inst.asOperands[0].eType == OPERAND_TYPE_TEMP)
					{
						if (raw2 && inst.asOperands[2].eType == OPERAND_TYPE_TEMP)
							rawCopyEdges.push_back({ inst.asOperands[0].ui32RegisterNumber, dmask, inst.asOperands[2].ui32RegisterNumber, inst.asOperands[2] });
						if (raw3 && inst.asOperands[3].eType == OPERAND_TYPE_TEMP)
							rawCopyEdges.push_back({ inst.asOperands[0].ui32RegisterNumber, dmask, inst.asOperands[3].ui32RegisterNumber, inst.asOperands[3] });
					}
					const bool raw = raw2 || raw3;
					if (raw) movcNeedsBits[i] = true;
					setDstKind(0, raw);
				}
				else if (op == OPCODE_SWAPC && inst.ui32NumOperands >= 5)
				{
					const uint8_t dmask0 = destLaneMask(inst.asOperands[0]);
					const uint8_t dmask1 = destLaneMask(inst.asOperands[1]);
					const uint8_t dmask = static_cast<uint8_t>(dmask0 | dmask1);
					const bool raw3 = operandMayBeRaw(shader, inst.asOperands[3], dmask, rawMask, intCbufferSlots);
					const bool raw4 = operandMayBeRaw(shader, inst.asOperands[4], dmask, rawMask, intCbufferSlots);
					for (uint32_t d = 0; d < 2; ++d)
					{
						if (inst.asOperands[d].eType != OPERAND_TYPE_TEMP) continue;
						const uint8_t dm = destLaneMask(inst.asOperands[d]);
						if (raw3 && inst.asOperands[3].eType == OPERAND_TYPE_TEMP)
							rawCopyEdges.push_back({ inst.asOperands[d].ui32RegisterNumber, dm, inst.asOperands[3].ui32RegisterNumber, inst.asOperands[3] });
						if (raw4 && inst.asOperands[4].eType == OPERAND_TYPE_TEMP)
							rawCopyEdges.push_back({ inst.asOperands[d].ui32RegisterNumber, dm, inst.asOperands[4].ui32RegisterNumber, inst.asOperands[4] });
					}
					const bool raw = raw3 || raw4;
					if (raw) movcNeedsBits[i] = true;
					setDstKind(0, raw);
					setDstKind(1, raw);
				}
				else
				{
					for (uint32_t d = 0; d < firstSrc; ++d) setDstKind(d, true);
				}
			}
		}

		// If a raw/integer copy feeds a wordTemp lane, keep the corresponding source lane raw too
		// so FXC never flushes a small integer through a float temporary at the copy boundary.
		bool edgeChanged = true;
		while (edgeChanged)
		{
			edgeChanged = false;
			for (const auto &edge : rawCopyEdges)
			{
				const uint8_t dm = static_cast<uint8_t>(wordLaneMask(edge.dstReg) & edge.dstMask);
				if (!dm) continue;
				uint8_t sm = srcLaneMask(edge.srcOp, dm);
				if ((wordLaneMask(edge.srcReg) & sm) != sm)
				{
					markWordTemp(edge.srcReg, sm);
					edgeChanged = true;
				}
			}
		}

		// Identify dead-after-use comparison instructions immediately consumed by a test or movc.
		for (size_t i = 0; i + 1 < n; ++i)
		{
			const auto &cmpInst = code[i];
			if (!isCmpOpcode(cmpInst.eOpcode) || cmpInst.ui32NumOperands < 3) continue;
			const Operand &dst = cmpInst.asOperands[0];
			if (dst.eType != OPERAND_TYPE_TEMP || dst.ui32RegisterNumber >= numTemps) continue;
			const uint32_t r = dst.ui32RegisterNumber;
			const uint8_t m = destLaneMask(dst);
			const auto &nxt = code[i + 1];
			const uint8_t after = stride ? liveAfter[(i + 1) * stride + r] : 0xFFu;
			if (nxt.eOpcode == OPCODE_IF || nxt.eOpcode == OPCODE_BREAKC ||
				nxt.eOpcode == OPCODE_CONTINUEC || nxt.eOpcode == OPCODE_RETC ||
				nxt.eOpcode == OPCODE_DISCARD)
			{
				// FXC's X4026 uniformity pass can taint an entire cbuffer when a compute loop exit
				// directly compares against a cbuffer operand inside varying flow control.
				if (shader->eShaderType == COMPUTE_SHADER &&
					(nxt.eOpcode == OPCODE_BREAKC || nxt.eOpcode == OPCODE_CONTINUEC) &&
					(cmpInst.asOperands[1].eType == OPERAND_TYPE_CONSTANT_BUFFER ||
					 cmpInst.asOperands[2].eType == OPERAND_TYPE_CONSTANT_BUFFER))
					continue;
				if (nxt.ui32NumOperands < 1) continue;
				const Operand &cond = nxt.asOperands[0];
				if (cond.eType != OPERAND_TYPE_TEMP || cond.ui32RegisterNumber != r || cond.eModifier != OPERAND_MODIFIER_NONE) continue;
				if ((m & (m - 1u)) != 0) continue; // must be a single lane
				const uint8_t cm = srcLaneMask(cond, 1u);
				if (cm != m) continue;
				if ((after & m) != 0) continue;
				fusedCmpNext[i] = 1;
			}
			else if (nxt.eOpcode == OPCODE_MOVC && nxt.ui32NumOperands >= 4)
			{
				const Operand &cond = nxt.asOperands[1];
				if (cond.eType != OPERAND_TYPE_TEMP || cond.ui32RegisterNumber != r || cond.eModifier != OPERAND_MODIFIER_NONE) continue;
				const uint8_t dmask = destLaneMask(nxt.asOperands[0]);
				if (dmask != m) continue;
				bool oneToOne = true;
				for (int b = 0; b < 4; ++b)
				{
					if (!(m & (1u << b))) continue;
					if (cond.eSelMode == OPERAND_4_COMPONENT_SELECT_1_MODE)
					{
						if ((m & (m - 1u)) != 0 || (1u << (cond.aui32Swizzle[0] & 3u)) != m) { oneToOne = false; break; }
					}
					else if (cond.eSelMode == OPERAND_4_COMPONENT_SWIZZLE_MODE)
					{
						if (static_cast<int>(cond.aui32Swizzle[b] & 3u) != b) { oneToOne = false; break; }
					}
				}
				if (!oneToOne) continue;
				const auto &src2 = nxt.asOperands[2];
				const auto &src3 = nxt.asOperands[3];
				if (src2.eType == OPERAND_TYPE_TEMP && src2.ui32RegisterNumber == r && (srcLaneMask(src2, dmask) & m)) continue;
				if (src3.eType == OPERAND_TYPE_TEMP && src3.ui32RegisterNumber == r && (srcLaneMask(src3, dmask) & m)) continue;
				const bool overwritten = nxt.asOperands[0].eType == OPERAND_TYPE_TEMP &&
					nxt.asOperands[0].ui32RegisterNumber == r && (dmask & m) == m;
				if ((after & m) != 0 && !overwritten) continue;
				fusedCmpNext[i] = 1;
			}
		}

		// Detect pure min-precision float temp registers so emitters avoid redundant casts.
		for (uint32_t r = 0; r < numTemps; ++r)
		{
			if (wordLaneMask(r) != 0) continue;
			OPERAND_MIN_PRECISION prec = OPERAND_MIN_PRECISION_DEFAULT;
			bool ok = true;
			bool wrote = false;
			for (size_t i = 0; i < n && ok; ++i)
			{
				const auto &inst = code[i];
				const auto op = inst.eOpcode;
				if (op == OPCODE_CUSTOMDATA || op == OPCODE_NOP) continue;
				const bool nonWrite = isNonWritingOpcode(op);
				const uint32_t firstSrc = nonWrite ? 0u : (isTwoDestOpcode(op) ? 2u : 1u);
				for (uint32_t d = 0; d < firstSrc && d < inst.ui32NumOperands; ++d)
				{
					const Operand &dst = inst.asOperands[d];
					if (dst.eType != OPERAND_TYPE_TEMP || dst.ui32RegisterNumber != r) continue;
					if (!isMinPrecFloat(dst.eMinPrecision)) { ok = false; break; }
					if (!wrote) { prec = dst.eMinPrecision; wrote = true; }
					else if (prec != dst.eMinPrecision) { ok = false; break; }
				}
				if (!ok) break;
				for (uint32_t k = firstSrc; k < inst.ui32NumOperands; ++k)
				{
					const Operand &src = inst.asOperands[k];
					if (src.eType != OPERAND_TYPE_TEMP || src.ui32RegisterNumber != r) continue;
					if (isIntegerLikeOpcode(op) || isAlwaysRawOpcode(op) || op == OPCODE_SWAPC || op == OPCODE_STORE_RAW ||
						(op == OPCODE_MOVC && movcNeedsBits[i]))
					{
						if (op != OPCODE_F32TOF16) { ok = false; break; }
					}
					if (op == OPCODE_STORE_STRUCTURED)
					{
						const Operand &tgt = inst.asOperands[0];
						const ResourceGroup grp = tgt.eType == OPERAND_TYPE_UNORDERED_ACCESS_VIEW ? RGROUP_UAV : RGROUP_TEXTURE;
						ShaderInfo *info = shader->sInfo;
						ResourceBinding *bi = nullptr;
						if (mWordBuffers.count({ grp, tgt.ui32RegisterNumber }) ||
							!info || !GetResourceFromBindingPoint(grp, tgt.ui32RegisterNumber, info, &bi))
						{
							ok = false; break;
						}
					}
					if (wrote && src.eMinPrecision != prec && src.eMinPrecision != OPERAND_MIN_PRECISION_DEFAULT)
					{
						ok = false; break;
					}
					if (!wrote && src.eMinPrecision != OPERAND_MIN_PRECISION_DEFAULT && !isMinPrecFloat(src.eMinPrecision))
					{
						ok = false; break;
					}
				}
			}
			if (ok && wrote) minFloatTemps[r] = prec;
		}
	}

	static unsigned parseRegNumber(const char *digits, size_t *endOffset = nullptr)
	{
		unsigned reg = 0;
		size_t k = 0;
		while (isdigit((unsigned char)digits[k]))
		{
			reg = reg * 10u + static_cast<unsigned>(digits[k] - '0');
			++k;
		}
		if (endOffset) *endOffset = k;
		return reg;
	}

	bool lineReferencesWordTemp(const char *line) const
	{
		for (const char *p = line; *p; ++p)
		{
			if (*p != 'r' || !isdigit((unsigned char)p[1])) continue;
			if (p != line && (isalnum((unsigned char)p[-1]) || p[-1] == '_' || p[-1] == '.')) continue;
			size_t len = 0;
			unsigned reg = parseRegNumber(p + 1, &len);
			const char *dot = p + 1 + len;
			if (*dot == '.')
			{
				uint8_t wm = wordLaneMask(reg);
				if (wm)
				{
					const char *sw = dot + 1;
					size_t swLen = strspn(sw, "xyzw");
					if (swLen && (swizzleLaneMask(sw, swLen) & wm)) return true;
				}
			}
			p += len;
		}
		return false;
	}

	// The other emitters express register reads as floats by default. At a
	// word-register boundary keep integer reads intact, and bitcast float reads.
	static size_t ClosingParen(const string &text, size_t open)
	{
		int depth = 0;
		for (size_t i = open; i < text.size(); ++i)
		{
			if (text[i] == '(') ++depth;
			else if (text[i] == ')' && --depth == 0) return i;
		}
		return string::npos;
	}

	string FormatWordTemps(const char *rawLine) const
	{
		string line(rawLine);
		size_t first = line.find_first_not_of(" \t");
		size_t assignment = string::npos;
		size_t width = 0;
		bool mixedAssign = false;
		unsigned mixedReg = 0;
		string mixedSwiz;
		uint8_t mixedMask = 0;
		for (size_t i = 0; (i = line.find('r', i)) != string::npos; ++i)
		{
			if (i + 1 >= line.size() || !isdigit((unsigned char)line[i + 1])) continue;
			if (i && (isalnum((unsigned char)line[i - 1]) || line[i - 1] == '_' || line[i - 1] == '.')) continue;
			size_t digits = 0;
			unsigned reg = parseRegNumber(line.c_str() + i + 1, &digits);
			size_t dot = i + 1 + digits;
			if (dot >= line.size() || line[dot] != '.') continue;
			uint8_t wm = wordLaneMask(reg);
			if (!wm) continue;
			size_t end = line.find_first_not_of("xyzw", dot + 1);
			if (end == string::npos || end == dot + 1) continue;
			const size_t swLen = end - dot - 1;
			const uint8_t sm = swizzleLaneMask(line.c_str() + dot + 1, swLen);
			if ((sm & wm) == 0) continue; // float lanes only on a split register
			const bool partial = (wm != 0xFu);
			const bool allWord = ((sm & wm) == sm);
			if (i == first && line.compare(end, 3, " = ") == 0)
			{
				assignment = end + 3;
				width = swLen;
				if (allWord)
				{
					if (partial)
					{
						line.insert(dot, "_u");
						assignment += 2;
						i += 2;
					}
				}
				else
				{
					mixedAssign = true;
					mixedReg = reg;
					mixedSwiz = line.substr(dot + 1, swLen);
					mixedMask = wm;
				}
				continue;
			}
			if (allWord)
			{
				if (partial)
				{
					line.insert(dot, "_u");
					end += 2;
				}
				if (line[end] == ')' && i >= 6 && line.compare(i - 6, 6, "asint(") == 0) continue;
				if (line[end] == ')' && i >= 7 && line.compare(i - 7, 7, "asuint(") == 0)
				{
					line.erase(end, 1);
					line.erase(i - 7, 7);
					i = end - 8;
					continue;
				}
				line.insert(end, ")");
				line.insert(i, "asfloat(");
				i = end + 8;
			}
			else
			{
				// Mixed float + word read on a split register (e.g. r2.zw where z=float, w=uint).
				const bool inAsUint = line[end] == ')' && i >= 7 && line.compare(i - 7, 7, "asuint(") == 0;
				const bool inAsInt = line[end] == ')' && i >= 6 && line.compare(i - 6, 6, "asint(") == 0;
				const string regStr = to_string(reg);
				const string sw = line.substr(dot + 1, swLen);
				string repl = (inAsUint || inAsInt ? "uint" : "float") + to_string(swLen) + "(";
				for (size_t k = 0; k < sw.size(); ++k)
				{
					if (k) repl += ", ";
					const char ch = sw[k];
					const bool isW = (swizzleLaneMask(&ch, 1) & wm) != 0;
					if (inAsUint || inAsInt)
						repl += isW ? ("r" + regStr + "_u." + ch) : ("asuint(r" + regStr + "." + ch + ")");
					else
						repl += isW ? ("asfloat(r" + regStr + "_u." + ch + ")") : ("r" + regStr + "." + ch);
				}
				repl += ")";
				if (inAsUint)
				{
					line.replace(i - 7, (end + 1) - (i - 7), repl);
					i = (i - 7) + repl.size() - 1;
				}
				else
				{
					line.replace(i, end - i, repl);
					i = i + repl.size() - 1;
				}
			}
		}
		if (assignment != string::npos)
		{
			size_t end = line.rfind(';');
			if (end == string::npos) throw runtime_error("Incomplete register assignment");
			string value = line.substr(assignment, end - assignment);
			string suffix = width == 1 ? "" : to_string(width);
			if (mixedAssign)
			{
				const string regStr = to_string(mixedReg);
				bool isBits = value.compare(0, 12, "asfloatbits(") == 0 && ClosingParen(value, 11) == value.size() - 1;
				bool isAsFloat = !isBits && value.compare(0, 8, "asfloat(") == 0 && ClosingParen(value, 7) == value.size() - 1;
				const string tmpDecl = string(preciseInstruction ? "precise " : "") + ((isBits || isAsFloat)
					? ("uint" + suffix + " _w = " + (isBits ? value.substr(12, value.size() - 13) : "asuint(" + value.substr(8)) + ";")
					: ("float" + suffix + " _w = " + value + ";"));
				string fDst, fSrc, wDst, wSrc;
				for (size_t k = 0; k < mixedSwiz.size(); ++k)
				{
					const char ch = mixedSwiz[k];
					const char srcCh = "xyzw"[k];
					if (swizzleLaneMask(&ch, 1) & mixedMask) { wDst += ch; wSrc += srcCh; }
					else { fDst += ch; fSrc += srcCh; }
				}
				string out = "  {\n  " + tmpDecl + "\n";
				if (isBits || isAsFloat)
				{
					out += "  r" + regStr + "." + fDst + " = asfloatbits(_w." + fSrc + ");\n";
					out += "  r" + regStr + "_u." + wDst + " = _w." + wSrc + ";\n";
				}
				else
				{
					out += "  r" + regStr + "." + fDst + " = _w." + fSrc + ";\n";
					out += "  r" + regStr + "_u." + wDst + " = asuint(_w." + wSrc + ");\n";
				}
				out += "  }\n";
				return out;
			}
			if (value.compare(0, 12, "asfloatbits(") == 0 && value.back() == ')')
				value = "(uint" + suffix + ")" + value.substr(11);
			else if (value.compare(0, 12, "asfloat(cmp(") == 0 && value.back() == ')')
				value = value.substr(8, value.size() - 9);
			else if (value.compare(0, 8, "asfloat(") == 0 && ClosingParen(value, 7) == value.size() - 1)
				// A plain copy must not pass through a float, or FXC flushes small integers.
				value = "asuint(" + value.substr(8);
			else
				value = "asuint((float" + suffix + ")(" + value + "))";
			line.replace(assignment, end - assignment, value);
		}
		else
		{
			// A plain copy from a word temp to a float temp must not pass through raw asfloat(),
			// or FXC flushes small integers (e.g. dynamic cbuffer/array indices) to zero.
			size_t eq = line.find(" = asfloat(");
			size_t semi = line.rfind(';');
			if (eq != string::npos && semi != string::npos && eq + 11 < line.size() && line[eq + 11] == 'r')
			{
				if (ClosingParen(line, eq + 10) == semi - 1)
					line.replace(eq + 3, 8, "asfloatbits(");
			}
		}
		return line;
	}

	bool lineReferencesIntegerIndexableTemp(const char *line) const
	{
		for (const char *p = line; *p; ++p)
		{
			if (*p != 'x' || !isdigit((unsigned char)p[1])) continue;
			if (p != line && (isalnum((unsigned char)p[-1]) || p[-1] == '_' || p[-1] == '.')) continue;
			size_t len = 0;
			unsigned slot = parseRegNumber(p + 1, &len);
			if (mIntegerIndexableTemps.count(slot) && p[1 + len] == '[') return true;
			p += len;
		}
		return false;
	}

	static string RewriteRawStoreValue(string value, size_t width)
	{
		string suffix = width == 1 ? "" : to_string(width);
		bool isPlainReg = false;
		if (value.size() >= 3 && value[0] == 'r' && isdigit((unsigned char)value[1]))
		{
			size_t rd = 0;
			parseRegNumber(value.c_str() + 1, &rd);
			size_t dot = 1 + rd;
			if (dot < value.size() && value[dot] == '.')
			{
				size_t rswLen = value.size() - dot - 1;
				if (rswLen == width && strspn(value.c_str() + dot + 1, "xyzw") == rswLen)
					isPlainReg = true;
			}
		}
		if (value.compare(0, 12, "asfloatbits(") == 0 && ClosingParen(value, 11) == value.size() - 1)
			return "(uint" + suffix + ")" + value.substr(11);
		if (value.compare(0, 12, "asfloat(cmp(") == 0 && value.back() == ')')
			return value.substr(8, value.size() - 9);
		if (value.compare(0, 8, "asfloat(") == 0 && ClosingParen(value, 7) == value.size() - 1)
			return "asuint(" + value.substr(8);
		if (isPlainReg)
			return "asuint(" + value + ")";
		return "asuint((float" + suffix + ")(" + value + "))";
	}

	bool lineReferencesIntegerOutput(const char *line) const
	{
		for (const char *p = line; *p; ++p)
		{
			if (*p != 'o' || !isdigit((unsigned char)p[1])) continue;
			if (p != line && (isalnum((unsigned char)p[-1]) || p[-1] == '_' || p[-1] == '.')) continue;
			size_t len = 0;
			unsigned slot = parseRegNumber(p + 1, &len);
			if (mIntegerOutputs.count(slot) && p[1 + len] == '.') return true;
			p += len;
		}
		return false;
	}

	string FormatIntegerOutputs(const char *rawLine) const
	{
		string line(rawLine);
		size_t first = line.find_first_not_of(" \t");
		size_t assignment = string::npos;
		size_t width = 0;
		for (size_t i = 0; (i = line.find('o', i)) != string::npos; ++i)
		{
			if (i + 1 >= line.size() || !isdigit((unsigned char)line[i + 1])) continue;
			if (i && (isalnum((unsigned char)line[i - 1]) || line[i - 1] == '_' || line[i - 1] == '.')) continue;
			size_t digits = 0;
			unsigned slot = parseRegNumber(line.c_str() + i + 1, &digits);
			if (!mIntegerOutputs.count(slot)) continue;
			size_t dot = i + 1 + digits;
			if (dot >= line.size() || line[dot] != '.') continue;
			size_t swStart = dot + 1;
			size_t end = line.find_first_not_of("xyzw", swStart);
			if (end == string::npos) end = line.size();
			const size_t swLen = end - swStart;
			if (swLen == 0 || swLen > 4) continue;
			if (i == first && line.compare(end, 3, " = ") == 0)
			{
				assignment = end + 3;
				width = swLen;
				i = end - 1;
				continue;
			}
			if (end < line.size() && line[end] == ')' &&
				((i >= 6 && line.compare(i - 6, 6, "asint(") == 0) ||
					(i >= 8 && line.compare(i - 8, 8, "asfloat(") == 0)))
			{
				i = end;
				continue;
			}
			if (end < line.size() && line[end] == ')' && i >= 7 && line.compare(i - 7, 7, "asuint(") == 0)
			{
				line.erase(end, 1);
				line.erase(i - 7, 7);
				i = end - 8;
				continue;
			}
			line.insert(end, ")");
			line.insert(i, "asfloat(");
			i = end + 8;
		}
		if (assignment != string::npos)
		{
			size_t end = line.rfind(';');
			if (end == string::npos) throw runtime_error("Incomplete integer output assignment");
			line.replace(assignment, end - assignment, RewriteRawStoreValue(line.substr(assignment, end - assignment), width));
		}
		else
		{
			size_t eq = line.find(" = asfloat(o");
			size_t semi = line.rfind(';');
			if (eq != string::npos && semi != string::npos && ClosingParen(line, eq + 10) == semi - 1)
				line.replace(eq + 3, 8, "asfloatbits(");
		}
		return line;
	}

	string FormatIntegerIndexableTemps(const char *rawLine) const
	{
		string line(rawLine);
		size_t first = line.find_first_not_of(" \t");
		size_t assignment = string::npos;
		size_t width = 0;
		for (size_t i = 0; (i = line.find('x', i)) != string::npos; ++i)
		{
			if (i + 1 >= line.size() || !isdigit((unsigned char)line[i + 1])) continue;
			if (i && (isalnum((unsigned char)line[i - 1]) || line[i - 1] == '_' || line[i - 1] == '.')) continue;
			size_t digits = 0;
			unsigned slot = parseRegNumber(line.c_str() + i + 1, &digits);
			if (!mIntegerIndexableTemps.count(slot)) continue;
			size_t open = i + 1 + digits;
			if (open >= line.size() || line[open] != '[') continue;
			int depth = 0;
			size_t close = string::npos;
			for (size_t k = open; k < line.size(); ++k)
			{
				if (line[k] == '[') ++depth;
				else if (line[k] == ']' && --depth == 0) { close = k; break; }
			}
			if (close == string::npos || close + 1 >= line.size() || line[close + 1] != '.') continue;
			size_t swStart = close + 2;
			size_t end = line.find_first_not_of("xyzw", swStart);
			if (end == string::npos) end = line.size();
			const size_t swLen = end - swStart;
			if (swLen == 0 || swLen > 4) continue;
			if (i == first && line.compare(end, 3, " = ") == 0)
			{
				assignment = end + 3;
				width = swLen;
				i = end - 1;
				continue;
			}
			if (end < line.size() && line[end] == ')' &&
				((i >= 6 && line.compare(i - 6, 6, "asint(") == 0) ||
					(i >= 8 && line.compare(i - 8, 8, "asfloat(") == 0)))
			{
				i = end;
				continue;
			}
			if (end < line.size() && line[end] == ')' && i >= 7 && line.compare(i - 7, 7, "asuint(") == 0)
			{
				line.erase(end, 1);
				line.erase(i - 7, 7);
				i = end - 8;
				continue;
			}
			line.insert(end, ")");
			line.insert(i, "asfloat(");
			i = end + 8;
		}
		if (assignment != string::npos)
		{
			size_t end = line.rfind(';');
			if (end == string::npos) throw runtime_error("Incomplete indexable temp assignment");
			line.replace(assignment, end - assignment, RewriteRawStoreValue(line.substr(assignment, end - assignment), width));
		}
		else
		{
			size_t eq = line.find(" = asfloat(x");
			size_t semi = line.rfind(';');
			if (eq != string::npos && semi != string::npos && ClosingParen(line, eq + 10) == semi - 1)
				line.replace(eq + 3, 8, "asfloatbits(");
		}
		return line;
	}

	// General output routine while decoding shader, to automatically apply indenting to HLSL code.
	// When we see a '{' or '}' we'll increase or decrease the indent.
	void appendOutput(const char* line)
	{
		string formatted;
		string formattedOut;
		string formatted2;
		if (!mIntegerIndexableTemps.empty() && lineReferencesIntegerIndexableTemp(line))
		{
			formatted = FormatIntegerIndexableTemps(line);
			line = formatted.c_str();
		}
		if (!mIntegerOutputs.empty() && lineReferencesIntegerOutput(line))
		{
			formattedOut = FormatIntegerOutputs(line);
			line = formattedOut.c_str();
		}
		if (hasWordTemps && lineReferencesWordTemp(line))
		{
			formatted2 = FormatWordTemps(line);
			line = formatted2.c_str();
		}
		if (preciseInstruction && strlen(line) > 2 && (line[2] == 'r' || line[2] == 'o' || line[2] == 'x'))
		{
			// Scope precise to the marked assignment, since the register is reused later.
			string assignment = line;
			size_t eq = assignment.find(" = ");
			if (eq != string::npos && assignment[2] != '{')
			{
				string dst = assignment.substr(2, eq - 2);
				bool word = (dst[0] == 'r' && isdigit((unsigned char)dst[1]) &&
					(dst.find("_u.") != string::npos || wordLaneMask(parseRegNumber(dst.c_str() + 1)) == 0xFu)) ||
					(dst[0] == 'o' && isdigit((unsigned char)dst[1]) && mIntegerOutputs.count(parseRegNumber(dst.c_str() + 1))) ||
					(dst[0] == 'x' && isdigit((unsigned char)dst[1]) && mIntegerIndexableTemps.count(parseRegNumber(dst.c_str() + 1)));
				string type = (word ? "uint" : "float") + swizCount(dst.c_str());
				formatted = "  { precise " + type + " _exact = " + assignment.substr(eq + 3, assignment.size() - eq - 4)
					+ " " + dst + " = _exact; }\n";
				line = formatted.c_str();
			}
		}
		bool open = (strchr(line, '{') != NULL);
		bool close = (strchr(line, '}') != NULL);

		if (close && (!open || strchr(line, '}') < strchr(line, '{')))
			nestCount--;
		if (mInFuncBody)
		{
			string &fb = mFuncBodyCode[mCurrentFbId];
			for (int i = 0; i < nestCount; i++)
				fb += indent;
			fb += line;
		}
		else
		{
			for (int i = 0; i < nestCount; i++)
				mOutput.insert(mOutput.end(), indent, indent + strlen(indent));
			mOutput.insert(mOutput.end(), line, line + strlen(line));
		}
		if (open && (!close || strchr(line, '}') < strchr(line, '{')))
			nestCount++;
	}

	// For StructuredBuffers, where the swizzle is really an offset modifier
	static string structuredMember(ShaderVarType *var, uint32_t &offset)
	{
		string name;
		if (var->Parent)
			name = structuredMember(var->Parent, offset);
		offset -= var->Offset;
		if (var->Name != "$Element")
			name += "." + var->Name;

		if (var->Elements)
		{
			// The index GetShaderVarFromOffset returns is crap, calculate it ourselves:
			uint32_t stride;
			ShaderVarSize(var, &stride);
			if (!stride) throw runtime_error("Empty structured buffer element");
			name += "[" + to_string(offset / stride) + "]";
			offset %= stride;
		}

		if (var->Class == SVC_VECTOR && var->Columns > 1)
			name += string(".") + "xyzw"[(offset / (var->Type == SVT_DOUBLE ? 8 : 4)) % 4];
		if (var->Class == SVC_MATRIX_ROWS || var->Class == SVC_MATRIX_COLUMNS)
		{
			const uint32_t lane = offset / 4;
			const bool rowMajor = var->Class == SVC_MATRIX_ROWS;
			const uint32_t row = rowMajor ? lane / var->Columns : lane % var->Rows;
			const uint32_t col = rowMajor ? lane % var->Columns : lane / var->Rows;
			name += "._m" + to_string(row) + to_string(col);
		}
		return name;
	}

	bool translate_structured_var(Shader *shader, const char *c, size_t &pos, size_t &size, Instruction *instr,
			std::string ret[4], SHADER_VARIABLE_TYPE types[4], char *idx, char *off, char *reg, Operand *texture, int swiz_offsets[4])
	{
		Operand dst0 = instr->asOperands[0];
		ResourceGroup group = (ResourceGroup)-1;
		ResourceBinding *bindInfo;
		char buffer[8192];

		applySwizzle(".x", fixImm(idx, instr->asOperands[1], true), true);
		applySwizzle(".x", fixImm(off, instr->asOperands[2], true), true);
		if (!isNativeUintInput(idx)) convertToInt(idx);
		if (!isNativeUintInput(off)) convertToInt(off);

		if (reg[0] == 't')
			group = RGROUP_TEXTURE;
		else if (reg[0] == 'u')
			group = RGROUP_UAV;
		// else 'g' = compute shader thread group shared memory, which will never have reflection info

		if (group != (ResourceGroup)-1 && !mWordBuffers.count({ group, texture->ui32RegisterNumber }) &&
			GetResourceFromBindingPoint(group, texture->ui32RegisterNumber, shader->sInfo, &bindInfo))
		{
			ConstantBuffer *layout = nullptr;
			GetConstantBufferFromBindingPoint(group, bindInfo->ui32BindPoint, shader->sInfo, &layout);
			if (!layout || layout->asVars.empty())
			{
				logDecompileError("Cannot locate struct layout for " + bindInfo->Name);
				return false;
			}
			const string &name = (group == RGROUP_TEXTURE ? mTextureNames : mUAVNames).at(texture->ui32RegisterNumber);
			const string element = name + "[" + idx + "]";
			for (int component = 0; component < 4; ++component)
			{
				if (!(dst0.ui32CompMask & (1 << component))) continue;
				// This StructuredBuffer is using a primitive type rather
				// than a structure (e.g. StructuredBuffer<float4> foo).
				ShaderVarType *var = &layout->asVars[0].sType;
				unsigned int base;
				if (sscanf_s(off, "%u", &base) == 1)
				{
					// Static offset:
					uint32_t offset = base + swiz_offsets[component];
					uint32_t swiz = offset % 16 / 4;
					int32_t index = -1, rebase = -1;
					if (var->Class == SVC_STRUCT && !GetShaderVarFromOffset(offset / 16, &swiz, layout, &var, &index, &rebase))
					{
						logDecompileError("Cannot locate variable in structure " + bindInfo->Name);
						return false;
					}
					// Static offset:
					ret[component] = element + structuredMember(var, offset);
				}
				else if (var->Class == SVC_VECTOR)
				{
					// Dynamic offset, use [] syntax:
					ret[component] = element + "[(" + off + " + " + to_string(swiz_offsets[component]) + ") / 4]";
				}
				else
				{
					logDecompileError("Dynamic byte offset in structured buffer " + bindInfo->Name);
					return false;
				}
				types[component] = var->Type;
			}
			return true;
		}
		else
		{
			// Missing reflection information - we have to use our fake
			// type information instead. Our fake type information is
			// an array of floats for the greatest compatibility with
			// any possible stride value that StructuredBuffers may posess,
			// but that means we have to break up instructions to assign
			// each component in the mask separately, adjusting the offset
			// based on the swizzle. TODO: We could recombine them using
			// a floatN(x,y,z,w); construct. We can't fix up types that
			// aren't floats here, because we won't know what types they
			// are until they are used - ideally we should switch to a
			// model that uses asfloat/asint where non-floats are used
			// to treat HLSL variables closer to typeless DX registers.
			// Treat the storage as uint so the same fields can also be used with Interlocked operations.
			stripMask(reg);
			string name = reg;
			if (group != (ResourceGroup)-1)
				name = (group == RGROUP_TEXTURE ? mTextureNames : mUAVNames).at(texture->ui32RegisterNumber);
			for (int component = 0; component < 4; component++) {
				if (!(dst0.ui32CompMask & (1 << component)))
					continue;
				// The swizzle is a bit more complicated than the mask here,
				// because it represents extra 32bit offsets in the structure,
				// which is one whole index in the "val" array in our fake type.
				const char *swiz_offset = "";
				switch (swiz_offsets[component]) {
					case  0: break;
					case  4: swiz_offset = "+1"; break;
					case  8: swiz_offset = "+2"; break;
					case 12: swiz_offset = "+3"; break;
					default: swiz_offset = "+?"; break;
				}
				// Writing it like this should work for both dynamic and static
				// offsets. We could pre-compute static offsets to clean up the
				// output, but since we've lost the swizzle by using fake types
				// it may actually be more informative to use this way:
				sprintf(buffer, "%s[%s].val[%s/4%s]",
						name.c_str(),
						ci(idx).c_str(),
						ci(off).c_str(),
						swiz_offset);
				ret[component] = buffer;
				const bool signedWord = (group == RGROUP_UAV && mSignedAtomicUAVs.count(texture->ui32RegisterNumber))
					|| (group == (ResourceGroup)-1 && mSignedAtomicTGSM.count(texture->ui32RegisterNumber));
				unsigned int baseOff = 0;
				if (group == RGROUP_UAV && mPerFieldWordUAVs.count(texture->ui32RegisterNumber) && sscanf_s(off, "%u", &baseOff) == 1)
				{
					const uint32_t wordIdx = (baseOff + static_cast<uint32_t>(swiz_offsets[component])) / 4u;
					ret[component] = name + "[" + ci(idx) + "].f" + to_string(wordIdx);
					types[component] = mSignedAtomicWordOffsets[texture->ui32RegisterNumber].count(wordIdx) ? SVT_INT : SVT_UINT;
				}
				else if (group == (ResourceGroup)-1 && mPerFieldWordTGSM.count(texture->ui32RegisterNumber) && sscanf_s(off, "%u", &baseOff) == 1)
				{
					const uint32_t wordIdx = (baseOff + static_cast<uint32_t>(swiz_offsets[component])) / 4u;
					ret[component] = name + "[" + ci(idx) + "].f" + to_string(wordIdx);
					types[component] = mSignedAtomicTGSMWordOffsets[texture->ui32RegisterNumber].count(wordIdx) ? SVT_INT : SVT_UINT;
				}
				else
					types[component] = signedWord ? SVT_INT : SVT_UINT;
			}
			return true;
		}
	}

	void parse_ld_structured(Shader *shader, const char *c, size_t &pos, size_t &size, Instruction *instr)
	{
		std::string translated[4];
		SHADER_VARIABLE_TYPE types[4] = {};

		// New variant found in Mordor.  Example:
		//   gInstanceBuffer                   texture  struct         r/o    0        1
		//   dcl_resource_structured t0, 16
		//   ld_structured_indexable(structured_buffer, stride=16)(mixed,mixed,mixed,mixed) r1.xyzw, r0.x, l(0), t0.xyzw
		// becomes:
		//   StructuredBuffer<float4> gInstanceBuffer : register(t0);
		//   ...
		//   float4 c0 = gInstanceBuffer[worldMatrixOffset];

		// Example from Mordor, with bizarre struct offsets:
		// struct BufferSrc
		// {
		//  float3 vposition;              // offset:    0
		//  float3 vvelocity;              // offset:   12
		//  float ftime;                   // offset:   24
		//  float fuserdata;               // offset:   28
		// };                              // offset:    0 size:    32
		//
		// StructuredBuffer<BufferSrc> BufferSrc_SB : register(t0);
		//
		// Working fxc code (unrolled is necessary):
		// ld_structured_indexable(structured_buffer, stride=32)(mixed,mixed,mixed,mixed) r3.xyzw, v0.x, l(16), t0.xyzw
		//  r3.x = BufferSrc_SB[v0.x].vvelocity.y;
		//  r3.y = BufferSrc_SB[v0.x].vvelocity.z;
		//  r3.z = BufferSrc_SB[v0.x].ftime.x;
		//  r3.w = BufferSrc_SB[v0.x].fuserdata.x;

		// Since this has no prior code, and the text based parser fails on this complicated command, we are switching
		// to using the structure from the James-Jones decoder.
		// http://msdn.microsoft.com/en-us/library/windows/desktop/hh447157(v=vs.85).aspx

		// Shader model 4: ld_structured dst, index, offset, register
		// Shader model 5: ld_structured_indexable(structured_buffer, stride=N) dst, index, offset, register
		// That extra space throws out the opN variables, so we need
		// to check which it is.
		char *dst = op1, *idx = op2, *off = op3, *reg = op4;
		if (!strncmp(op1, "stride", 6))
			dst = op2, idx = op3, off = op4, reg = op5; // Note comma operator
		Operand dst0 = instr->asOperands[0];
		Operand texture = instr->asOperands[3];

		remapTarget(dst);
		applySwizzle(dst, reg);

		// The swizzle represents extra 32bit offsets within the structure:
		int swiz_offsets[4] = {0, 4, 8, 12};
		for (int component = 0; component < 4; component++) {
			switch (texture.aui32Swizzle[component]) {
				case OPERAND_4_COMPONENT_X: swiz_offsets[component] = 0; break;
				case OPERAND_4_COMPONENT_Y: swiz_offsets[component] = 4; break;
				case OPERAND_4_COMPONENT_Z: swiz_offsets[component] = 8; break;
				case OPERAND_4_COMPONENT_W: swiz_offsets[component] = 12; break;
			}
		}

		if (translate_structured_var(shader, c, pos, size, instr, translated, types, idx, off, reg, &texture, swiz_offsets))
		{
			// Returning all components combined together:
			// A destination component can also be the index, so read every lane before writing any.
			string value;
			int count = 0;
			for (int component = 0; component < 4; ++component)
			{
				if (!(dst0.ui32CompMask & (1 << component))) continue;
				if (count++) value += ", ";
				string lane = translated[component];
				if (types[component] == SVT_UINT || types[component] == SVT_INT)
					lane = "asfloatbits(" + lane + ")";
				else if (types[component] == SVT_DOUBLE)
				{
					const int sub = (swiz_offsets[component] % 8) / 4;
					lane = string("asfloatbits(_d2u(") + lane + ")." + (sub ? "y)" : "x)");
				}
				value += lane;
			}
			if (count > 1) value = "float" + to_string(count) + "(" + value + ")";
			appendOutput(("  " + string(writeTarget(dst)) + " = " + value + ";\n").c_str());
		}

		removeBoolean(op1);
	}

	void parse_store_structured(Shader *shader, const char *c, size_t &pos, size_t &size, Instruction *instr)
	{
		std::string translated[4];
		SHADER_VARIABLE_TYPE types[4] = {};

		// store_structured u1.x, v0.x, l(0), v1.x
		char *dst = op1, *idx = op2, *off = op3, *src = op4;
		Operand dst0 = instr->asOperands[0];
		Operand src0 = instr->asOperands[3];

		remapTarget(dst);
		int swiz_offsets[4] = {0, 4, 8, 12};

		if (translate_structured_var(shader, c, pos, size, instr, translated, types, idx, off, dst, &dst0, swiz_offsets))
		{
			for (int component = 0; component < 4; ++component)
			{
				if (!(dst0.ui32CompMask & (1 << component))) continue;
				if (types[component] == SVT_DOUBLE)
				{
					if (component + 1 < 4 && (dst0.ui32CompMask & (1 << (component + 1))))
					{
						string loMask = string(".") + "xyzw"[component];
						string hiMask = string(".") + "xyzw"[component + 1];
						strcpy_s(op5, src); applySwizzle(loMask.c_str(), fixImm(op5, src0, false), false);
						strcpy_s(op6, src); applySwizzle(hiMask.c_str(), fixImm(op6, src0, false), false);
						appendOutput(("  " + translated[component] + " = asdouble(asuint(" + op5 + "), asuint(" + op6 + "));\n").c_str());
						++component;
					}
					continue;
				}
				bool integer = types[component] == SVT_UINT || types[component] == SVT_INT;
				strcpy(op5, src);
				string mask = string(".") + "xyzw"[component];
				applySwizzle(mask.c_str(), fixImm(op5, src0, integer), integer);
				if (integer) integerOperand(op5, types[component] == SVT_UINT);
				// FXC rejects unconditional stores to a fixed UAV word from a whole group (X3694).
				// An exchange preserves every thread's store without choosing a new winning lane.
				if (multiThreadGroup && !nestCount && shader->ui32MajorVersion >= 5 &&
					(types[component] == SVT_UINT || types[component] == SVT_INT) &&
					dst0.eType == OPERAND_TYPE_UNORDERED_ACCESS_VIEW && instr->asOperands[1].eType == OPERAND_TYPE_IMMEDIATE32 &&
					instr->asOperands[2].eType == OPERAND_TYPE_IMMEDIATE32)
					appendOutput(("  { " + string(types[component] == SVT_INT ? "int" : "uint") + " _old; InterlockedExchange(" + translated[component] + ", " + op5 + ", _old); }\n").c_str());
				else
					appendOutput(("  " + translated[component] + " = " + op5 + ";\n").c_str());
			}
		}
	}

	//dx9
	//get component from Instruction
	string GetComponentStrFromInstruction(Instruction * instr, int opIndex)
	{
		assert(instr != NULL);
		char * componentX = "x";
		char * componentY = "y";
		char * componentZ = "z";
		char * componentW = "w";
		char * component[] = { componentX, componentY, componentZ, componentW };


		char buff[opcodeSize];
		buff[0] = 0;

		if (instr->asOperands[opIndex].eSelMode == OPERAND_4_COMPONENT_MASK_MODE)
		{
			if (instr->asOperands[opIndex].ui32CompMask & OPERAND_4_COMPONENT_MASK_X)
			{
				sprintf_s(buff, opcodeSize, "%s", componentX);
			}

			if (instr->asOperands[opIndex].ui32CompMask & OPERAND_4_COMPONENT_MASK_Y)
			{
				sprintf_s(buff, opcodeSize, "%s%s", buff, componentY);
			}

			if (instr->asOperands[opIndex].ui32CompMask & OPERAND_4_COMPONENT_MASK_Z)
			{
				sprintf_s(buff, opcodeSize, "%s%s", buff, componentZ);
			}

			if (instr->asOperands[opIndex].ui32CompMask & OPERAND_4_COMPONENT_MASK_W)
			{
				sprintf_s(buff, opcodeSize, "%s%s", buff, componentW);
			}

		}
		else if (instr->asOperands[opIndex].eSelMode == OPERAND_4_COMPONENT_SWIZZLE_MODE)
		{
			for (int i = 0; i < 4; i++)
			{
				sprintf_s(buff, opcodeSize, "%s%s", buff, component[instr->asOperands[opIndex].aui32Swizzle[i]]);
			}
		}
		else if ((instr->asOperands[opIndex].eSelMode == OPERAND_4_COMPONENT_SELECT_1_MODE))
		{
			sprintf_s(buff, opcodeSize, "%s", component[instr->asOperands[opIndex].aui32Swizzle[0]]);
		}

		return string(buff);
	}

	//0 different, 1 same, 2 same but sign different
	int IsInstructionOperandSame(Instruction * instr1, int opIndex1, Instruction * instr2, int opIndex2, const char * instr1Op1 = NULL, const char * instr2Op1 = NULL)
	{
		Operand & op1 = instr1->asOperands[opIndex1];
		Operand & op2 = instr2->asOperands[opIndex2];

		string component1 = GetComponentStrFromInstruction(instr1, opIndex1);
		string component2 = GetComponentStrFromInstruction(instr2, opIndex2);

		char buff1[opcodeSize];
		char buff2[opcodeSize];
		sprintf_s(buff1, opcodeSize, "r%d.%s", op1.ui32RegisterNumber, component1.c_str());
		sprintf_s(buff2, opcodeSize, "r%d.%s", op2.ui32RegisterNumber, component2.c_str());


		if (instr1Op1 != NULL)
		{
			char buff3[opcodeSize];
			sprintf_s(buff3, opcodeSize, ".%s", instr1Op1);
			applySwizzle(buff3, buff1);
		}

		if (instr2Op1 != NULL)
		{
			if (instr1Op1 == NULL)
			{
				applySwizzle(".xyz", buff1);
			}

			char buff4[opcodeSize];
			sprintf_s(buff4, opcodeSize, ".%s", instr2Op1);
			applySwizzle(buff4, buff2);
		}

		bool same = false;

		if (strcmp(buff1, buff2) == 0)
		{
			same = true;
		}

		if (same)
		{
			if (((op1.eModifier == OPERAND_MODIFIER_NEG || op1.eModifier == OPERAND_MODIFIER_ABSNEG) && (op2.eModifier == OPERAND_MODIFIER_NONE || op2.eModifier == OPERAND_MODIFIER_ABS)) ||
				((op2.eModifier == OPERAND_MODIFIER_NEG || op2.eModifier == OPERAND_MODIFIER_ABSNEG) && (op1.eModifier == OPERAND_MODIFIER_NONE || op1.eModifier == OPERAND_MODIFIER_ABS)))
			{
				return 2;
			}

			return 1;
		}

		return 0;
	}
	//dx9

	// FXC can abort when flattening both arms into the same output while a
	// temporary from that branch stays live. Preserve this simple math branch.
	static bool BranchWritesOutput(const vector<Instruction> &code, size_t start)
	{
		const Operand *first = nullptr;
		for (size_t i = start + 1; i < code.size(); ++i)
		{
			switch (code[i].eOpcode)
			{
				case OPCODE_ADD: case OPCODE_MUL: case OPCODE_MAD: case OPCODE_MOV:
					break;
				case OPCODE_ELSE: case OPCODE_ENDIF:
				{
					const auto &prev = code[i - 1];
					const auto &dst = prev.asOperands[0];
					if (prev.eOpcode != OPCODE_MOV || dst.eType != OPERAND_TYPE_OUTPUT) return false;
					if (code[i].eOpcode == OPCODE_ENDIF)
						return first && dst.ui32RegisterNumber == first->ui32RegisterNumber && dst.ui32CompMask == first->ui32CompMask;
					first = &dst;
					break;
				}
				default: return false;
			}
		}
		return false;
	}

	// Gradients inside a UAV-dependent branch require flattening, but FXC cannot
	// flatten writes. Split a straight-line branch only when the stores come last.
	static size_t GradientBranchSplit(const vector<Instruction> &code, size_t start)
	{
		bool gradients = false;
		size_t split = 0;
		for (size_t i = start + 1; i < code.size(); ++i)
		{
			switch (code[i].eOpcode)
			{
				case OPCODE_ENDIF: return gradients ? split : 0;
				case OPCODE_STORE_UAV_TYPED: case OPCODE_STORE_RAW: case OPCODE_STORE_STRUCTURED:
					if (!split) split = i;
					break;
				case OPCODE_SAMPLE: case OPCODE_SAMPLE_B: case OPCODE_SAMPLE_C:
				case OPCODE_DERIV_RTX: case OPCODE_DERIV_RTY:
					if (split) return 0;
					gradients = true;
					break;
				case OPCODE_IF: case OPCODE_ELSE: case OPCODE_LOOP: case OPCODE_SWITCH:
				case OPCODE_RET: case OPCODE_RETC: case OPCODE_DISCARD: case OPCODE_BREAK:
				case OPCODE_BREAKC: case OPCODE_CONTINUE: case OPCODE_CONTINUEC:
					return 0;
				default:
					if (code[i].eOpcode >= OPCODE_ATOMIC_AND && code[i].eOpcode <= OPCODE_SYNC) return 0;
			}
		}
		return 0;
	}

	// Optimized FXC can treat fixed elements as uninitialized after a loop fills
	// the array through a register index. Avoid clearing unrelated arrays.
	static bool NeedsArrayInitializer(const vector<Instruction> &code, uint32_t slot)
	{
		bool indexedWrite = false;
		for (const auto &inst : code)
		{
			for (uint32_t i = 0; i < inst.ui32NumOperands; ++i)
			{
				const Operand &op = inst.asOperands[i];
				if (op.eType != OPERAND_TYPE_INDEXABLE_TEMP || op.iIndexDims != 2 || op.aui32ArraySizes[0] != slot)
					continue;
				if (i == 0 && op.eIndexRep[1] != OPERAND_INDEX_IMMEDIATE32)
					indexedWrite = true;
				else if (indexedWrite && i != 0 && op.eIndexRep[1] == OPERAND_INDEX_IMMEDIATE32)
					return true;
			}
		}
		return false;
	}

	void ParseCode(Shader *shader, const char *c, size_t size)
	{
		mOutputRegisterValues.clear();
		mBooleanRegisters.clear();
		mCodeStartPos = mOutput.size();

		char buffer[8192];
		size_t pos = 0;
		unsigned int iNr = 0;
		bool skip_shader = false;
		bool indexedInputs = false;

		const bool isHull = shader->eShaderType == HULL_SHADER;
		vector<Instruction> *instructions = isHull ? nullptr : &shader->asPhase[MAIN_PHASE].ppsInst[0];
		size_t inst_count = isHull ? 0 : instructions->size();
		uint32_t forkIdx = 0, joinIdx = 0;
		bool inSubPhase = false;
		bool ctrlReturned = false;
		bool hullPhaseDoWhile = false;
		if (!shader->dx9Shader && !isHull) AnalyzeTempRegisters(shader, *instructions);
		bool readUAV = false;
		size_t splitStore = 0;

		while (pos < size && (isHull || iNr < inst_count))
		{
			Instruction *instr = (instructions && iNr < inst_count) ? &(*instructions)[iNr] : nullptr;
			if (instr && instr->eOpcode == OPCODE_CUSTOMDATA)
			{
				++iNr;
				continue;
			}

			// Now ignore '#line' or 'undecipherable' debug info (DefenseGrid2)
			if (!strncmp(c + pos, "#line", 5) ||
				!strncmp(c + pos, "undecipherable", 14))
			{
				NextLine(c, pos, size);
				continue;
			}

			// And the dissassembler apparently can add trailing \0 characters
			// and blank lines to the buffer in the debug case.
			if (c[pos] == '\r' || c[pos] == 0x0a || c[pos] == 0x00)
			{
				pos++;
				continue;
			}

			// Ignore comments. 
			if (!strncmp(c + pos, "//", 2))
			{
				NextLine(c, pos, size);
				continue;
			}
			// Read statement.
			if (ReadStatement(c + pos) < 1)
			{
				logDecompileError("Error parsing statement: " + string(c + pos, min(size - pos, size_t(80))));
				return;
			}
			//LogDebug("parsing statement %s with args %s %s %s %s %s %s %s %s %s %s %s %s %s %s %s\n", statement,
			//	op1, op2, op3, op4, op5, op6, op7, op8, op9, op10, op11, op12, op13, op14, op15);
			//

			// Some shaders seen in World of Diving contain multiple shader programs.
			// Ignore any instructions from old shader models that we do not handle to
			// avoid crashes.
			if (!shader->dx9Shader && (
			    !strncmp(statement, "vs_1", 4) || !strncmp(statement, "vs_2", 4) ||
			    !strncmp(statement, "ps_1", 4) || !strncmp(statement, "ps_2", 4))) {
				skip_shader = true;
				NextLine(c, pos, size);
				continue;
			}

			if (!strncmp(statement, "vs_", 3) ||
				(!strncmp(statement, "hs_", 3) && isdigit((unsigned char)statement[3])) ||
				!strncmp(statement, "ds_", 3) ||
				!strncmp(statement, "gs_", 3) ||
				!strncmp(statement, "ps_", 3) ||
				!strncmp(statement, "cs_", 3))
			{
				skip_shader = false;
				mShaderType = statement;
			}
			else if (skip_shader)
			{
				NextLine(c, pos, size);
				continue;
			}
			else if (!strcmp(statement, "def"))		//dx9 const
			{
				int registerIndex = atoi(&op1[1]);


				ConstantValue value;
				value.name = op1;
				value.x = (float)atof(op2);
				value.y = (float)atof(op3);
				value.z = (float)atof(op4);
				value.w = (float)atof(op5);

				mConstantValues[registerIndex] = value;
			} //dx9
			else if (!strcmp(statement, "dcl_immediateConstantBuffer"))
			{
				if (isHull) { NextLine(c, pos, size); continue; }
				for (const Declaration &decl : shader->asPhase[MAIN_PHASE].ppsDecl[0])
				{
					if (decl.eOpcode != OPCODE_CUSTOMDATA || !decl.ui32NumOperands)
						continue;
					// FXC flushes denormals in float initializers, including small integer bit patterns.
					auto needsBits = [](uint32_t word) { return word != 0 && !(word & 0x7f800000); };
					for (uint32_t i = 0; i < decl.ui32NumOperands; ++i)
					{
						const ICBVec4 &v = decl.asImmediateConstBuffer[i];
						if (needsBits(v.a) || needsBits(v.b) || needsBits(v.c) || needsBits(v.d))
							mIntegerICB = true;
					}
					auto literal = [&](uint32_t bits) { return mIntegerICB ? to_string(bits) + "u" : floatLiteral(bits); };
					string type = mIntegerICB ? "uint4" : "float4";
					string icb = (mHasSubroutines ? "static const " : "  const ") + type + " icb[] = {\n";
					for (uint32_t i = 0; i < decl.ui32NumOperands; ++i)
					{
						const ICBVec4 &v = decl.asImmediateConstBuffer[i];
						icb += "    " + type + "(" + literal(v.a) + ", " + literal(v.b) + ", " + literal(v.c) + ", " + literal(v.d) + ")";
						icb += i + 1 == decl.ui32NumOperands ? "\n" : ",\n";
					}
					icb += mHasSubroutines ? "};\n" : "  };\n";
					if (mHasSubroutines)
					{
						mOutput.insert(mOutput.begin() + (mCodeStartPos - mSubroutineDeclBackOffset), icb.begin(), icb.end());
						mCodeStartPos += icb.size();
					}
					else
						mOutput.insert(mOutput.end(), icb.begin(), icb.end());
					break;
				}
			}
			else if (!strcmp(statement, "dcl_constantbuffer"))
			{
				char *strPos46 = strstr(op1, "cb"); // Match d3dcompiler_46 disassembly
				char *strPos47 = strstr(op1, "CB"); // Match d3dcompiler_47 disassembly
				char *strPos = strPos46 ? strPos46 : strPos47;
				if (strPos)
				{
					int bufIndex = 0;
					if (sscanf_s(strPos + 2, "%d", &bufIndex) != 1)
					{
						logDecompileError("Error parsing buffer register index: " + string(op1));
						return;
					}
					strPos = strchr(op1, '[');
					if (!strPos)
					{
						logDecompileError("5 Error parsing buffer offset: " + string(op1));
						return;
					}
					int bufSize = 0;
					if (sscanf_s(strPos + 1, "%d", &bufSize) != 1)
					{
						logDecompileError("Error parsing buffer size: " + string(op1));
						return;
					}
					// In the case where headers have been stripped, we will not have any CBufferNames,
					// but we will have these dcl_constantbuffer declarations.  We are now using
					// the absence of any mCBufferNames as indication that we have stripped headers,
					// and create the fake cb2 style names as the best we can do.  
					// Not sure this will work in all cases, because the offsets into the buffer are
					// not required to be zero for the first element, but we have no other info here.
					// There will still always be a single cbuffer in here, since it is made in ParseBufferDefinitions.
					// Test this slot specifically. One reflected buffer also has valid field names.
					if (bufIndex < 0 || bufIndex > 15 || bufSize < 0 || bufSize > 4096)
					{
						logDecompileError("Invalid constant buffer declaration: " + string(op1));
						return;
					}
					auto first = mCBufferData.lower_bound(bufIndex << 16);
					if (model51 && ranges.at("b" + to_string(bufIndex)).array())
					{
						sprintf_s(buffer, "struct CB%dData { float4 data[%d]; };\nConstantBuffer<CB%dData> %s : register(b%d);\n",
							bufIndex, bufSize ? bufSize : 4096, bufIndex, CBufferIdentifier(bufIndex).c_str(), bufIndex);
						mOutput.insert(mOutput.begin(), buffer, buffer + strlen(buffer));
						mCodeStartPos += strlen(buffer);
					}
					else if (first == mCBufferData.end() || (first->first >> 16) != bufIndex)
					{
						BufferEntry e;
						e.bt = DT_float4;
						e.strides.push_back(1);
						if (!bufSize)
							bufSize = 4096;
						e.matrixRow = 0;
						e.isRowMajor = false;
						sprintf(buffer, "cbuffer %s : register(b%d)\n"
							"{\n"
							"  float4 cb%d[%d];\n"
							"}\n\n", CBufferIdentifier(bufIndex).c_str(), bufIndex, bufIndex, bufSize);
						mOutput.insert(mOutput.begin(), buffer, buffer + strlen(buffer));
						mCodeStartPos += strlen(buffer);
						for (int j = 0; j < bufSize; ++j)
						{
							sprintf(buffer, "cb%d[%d]", bufIndex, j);
							e.Name = buffer;
							mCBufferData[(bufIndex << 16) + j * 16] = e;
						}
					}
				}
			}
			else if (!strcmp(statement, "dcl_resource_structured") || !strncmp(statement, "dcl_uav_structured", strlen("dcl_uav_structured")))
			{
				bool uav = statement[4] == 'u';
				char prefix = uav ? 'u' : 't';
				int bufIndex = 0;
				int bufStride = 0;
				if (sscanf_s(&op1[1], "%d", &bufIndex) != 1)
				{
					logDecompileError("Error parsing structured buffer register: " + string(op1));
					return;
				}
				if (sscanf_s(op2, "%d", &bufStride) != 1)
				{
					logDecompileError("Error parsing structured buffer stride: " + string(op2));
					return;
				}
				// Similar concern to the constant buffers missing reflection info above - if we don't
				// have the structure definitions we have to manufacture our own. Without type information
				// we assume everything is a float because we can't do any better. This is worse news than
				// a constant buffer missing reflection info as structured buffers tend to contain much
				// more varied data types than constant buffers in practice. Ideally we should move to
				// a model where we do reinterpret casts whenever we need something other than a float.
				auto &names = uav ? mUAVNames : mTextureNames;
				if (!names.count(bufIndex))
				{
					string name = string(1, prefix) + to_string(bufIndex);
					string rw = uav ? (strstr(statement, "_rov") ? "RasterizerOrdered" : "RW") : "";
					if (uav && strstr(statement, "_glc")) rw = "globallycoherent " + rw;
					names[bufIndex] = name;
					(uav ? mUAVType : mTextureType)[bufIndex] = rw + "StructuredBuffer<" + name + "_t>";
					string decl;
					if (uav && mPerFieldWordUAVs.count(bufIndex))
					{
						const auto &sOffs = mSignedAtomicWordOffsets[bufIndex];
						decl = "struct " + name + "_t {\n";
						const int words = bufStride / 4;
						for (int w = 0; w < words; ++w)
							decl += "  " + string(sOffs.count(static_cast<uint32_t>(w)) ? "int" : "uint") + " f" + to_string(w) + ";\n";
						decl += "};\n" + rw + "StructuredBuffer<" + name + "_t> " + name + " : register(" + name + ");\n\n";
					}
					else
					{
						const char *wordType = (uav && mSignedAtomicUAVs.count(bufIndex)) ? "int" : "uint";
						sprintf(buffer, "struct %c%d_t {\n"
							"  %s val[%d];\n"
							"};\n"
							"%sStructuredBuffer<%c%d_t> %c%d : register(%c%d);\n\n",
							prefix, bufIndex, wordType, bufStride / 4, rw.c_str(),
							prefix, bufIndex, prefix, bufIndex, prefix, bufIndex);
						decl = buffer;
					}
					mOutput.insert(mOutput.begin(), decl.begin(), decl.end());
					mCodeStartPos += decl.size();

					if (bufStride % 4) {
						// I don't think this is ordinarily possible since almost all data types are 32bits
						// (or a pair of 2x32bit fields in the case of a double). Half types and minimum
						// precision types can theoretically be 16 bits on embedded implementations,
						// but in practice are 32bits on PC. If it does happen we need to know about it:
						sprintf(buffer, "FIXME: StructuredBuffer t%d stride %d is not a multiple of 4\n\n",
								bufIndex, bufStride);
						mOutput.insert(mOutput.begin(), buffer, buffer + strlen(buffer));
						mCodeStartPos += strlen(buffer);
					}
				}
			}
			else if (!strcmp(statement, "dcl_tgsm_structured"))
			{
				int bufIndex = 0;
				int bufStride = 0;
				int bufCount = 0;
				if (sscanf_s(op1, "g%d", &bufIndex) != 1)
				{
					logDecompileError("Error parsing tgsm structured buffer register: " + string(op1));
					return;
				}
				if (sscanf_s(op2, "%d", &bufStride) != 1)
				{
					logDecompileError("Error parsing tgsm structured buffer stride: " + string(op2));
					return;
				}
				if (sscanf_s(op3, "%d", &bufCount) != 1)
				{
					logDecompileError("Error parsing tgsm structured buffer count: " + string(op3));
					return;
				}
				// HLSL accepts the register(gN) syntax, but seems to disregard it, and
				// doesn't matter anyway since these don't correspond to any externally
				// bound resources. Use an inline type definition for conciseness:
				const bool isSigned = mSignedAtomicTGSM.count(bufIndex) != 0;
				mGroupSharedTypes[bufIndex] = isSigned ? "StructuredBuffer<int>" : "StructuredBuffer<uint>";
				string decl;
				if (mPerFieldWordTGSM.count(bufIndex))
				{
					const auto &sOffs = mSignedAtomicTGSMWordOffsets[bufIndex];
					decl = "groupshared struct {";
					const int words = bufStride / 4;
					for (int w = 0; w < words; ++w)
						decl += " " + string(sOffs.count(static_cast<uint32_t>(w)) ? "int" : "uint") + " f" + to_string(w) + ";";
					decl += " } g" + to_string(bufIndex) + "[" + to_string(bufCount) + "];\n";
				}
				else
				{
					sprintf(buffer, "groupshared struct { %s val[%d]; } g%d[%d];\n",
						isSigned ? "int" : "uint", bufStride / 4, bufIndex, bufCount);
					decl = buffer;
				}
				mOutput.insert(mOutput.begin(), decl.begin(), decl.end());
				mCodeStartPos += decl.size();
			}
			// Create new map entries if there aren't any for dcl_sampler.  This can happen if
			// there is no Resource Binding section in the shader.  TODO: probably needs to handle arrays too.
			else if (!strcmp(statement, "dcl_sampler"))
			{
				if (op1[0] == 's')
				{
					int bufIndex = 0;
					if (sscanf_s(op1, "s%d", &bufIndex) != 1)
					{
						logDecompileError("Error parsing sampler register index: " + string(op1));
						return;
					}
					if (!strcmp(op2, "mode_default"))
					{
						map<int, string>::iterator i = mSamplerNames.find(bufIndex);
						if (i == mSamplerNames.end())
						{
							sprintf(buffer, "s%d_s", bufIndex);
							mSamplerNames[bufIndex] = buffer;
							sprintf(buffer, "SamplerState %s : register(s%d);\n\n", mSamplerNames[bufIndex].c_str(), bufIndex);
							mOutput.insert(mOutput.begin(), buffer, buffer + strlen(buffer));
							mCodeStartPos += strlen(buffer);
						}
					}
					else if (!strcmp(op2, "mode_comparison"))
					{
						map<int, string>::iterator i = mSamplerComparisonNames.find(bufIndex);
						if (i == mSamplerComparisonNames.end())
						{
							sprintf(buffer, "s%d_s", bufIndex);
							mSamplerComparisonNames[bufIndex] = buffer;
							sprintf(buffer, "SamplerComparisonState %s : register(s%d);\n\n", mSamplerComparisonNames[bufIndex].c_str(), bufIndex);
							mOutput.insert(mOutput.begin(), buffer, buffer + strlen(buffer));
							mCodeStartPos += strlen(buffer);
						}
					}
					else
					{
						logDecompileError("Error parsing dcl_sampler type: " + string(op2));
						return;
					}
				}
			}
			// for all of these dcl_resource_texture* variants, if we don't have any header information
			// available, we try to fall back to the raw text definitions, and use registers instead of
			// named variable.  A big problem though is that the count is unknown if we have no headers,
			// so it should be Texture2D<float2> for example, but we only see (float,float,float,float).
			// With no headers and no reflection this can't be done, so for now we'll set them to <*4>
			// as the most common use case. But only for this case where the game is being hostile.
			// It will probably require hand tuning to correct usage of those texture registers.
			// Also unlikely to work for the (mixed,mixed,mixed,mixed) case.  <mixed4> will be wrong.
			else if (!strcmp(statement, "dcl_resource_raw") || !strncmp(statement, "dcl_uav_raw", strlen("dcl_uav_raw")))
			{
				bool uav = statement[4] == 'u';
				int slot = atoi(op1 + 1);
				if (!(uav ? mUAVNames : mTextureNames).count(slot))
					CreateRawFormat("ByteAddressBuffer", slot, uav);
			}
			else if (!strcmp(statement, "dcl_tgsm_raw"))
			{
				int bytes = atoi(op2);
				int slot = atoi(op1 + 1);
				const bool isSigned = mSignedAtomicTGSM.count(slot) != 0;
				mGroupSharedTypes[slot] = "ByteAddressBuffer";
				string decl;
				if (mPerFieldWordTGSM.count(slot))
				{
					const auto &sOffs = mSignedAtomicTGSMWordOffsets[slot];
					decl = "groupshared struct {";
					const int words = bytes / 4;
					for (int w = 0; w < words; ++w)
						decl += " " + string(sOffs.count(static_cast<uint32_t>(w)) ? "int" : "uint") + " f" + to_string(w) + ";";
					decl += " } g" + to_string(slot) + ";\n";
				}
				else
				{
					sprintf(buffer, "groupshared %s g%d[%d];\n", isSigned ? "int" : "uint", slot, bytes / 4);
					decl = buffer;
				}
				mOutput.insert(mOutput.begin(), decl.begin(), decl.end());
				mCodeStartPos += decl.size();
			}
			else if (!strncmp(statement, "dcl_uav_typed_", strlen("dcl_uav_typed_")))
			{
				int slot = atoi(op2 + 1);
				if (!mUAVNames.count(slot))
				{
					string dim = statement + strlen("dcl_uav_typed_");
					dim = dim.substr(0, dim.find('_'));
					static const map<string, string> types = {
						{ "buffer", "Buffer" }, { "texture1d", "Texture1D" }, { "texture1darray", "Texture1DArray" },
						{ "texture2d", "Texture2D" }, { "texture2darray", "Texture2DArray" }, { "texture3d", "Texture3D" }
					};
					auto type = types.find(dim);
					if (type == types.end())
						logDecompileError("Unknown typed UAV dimension: " + dim);
					else
						CreateRawFormat(type->second, slot, true, 0, mAtomicUAVs.count(slot) != 0);
				}
			}
			else if (!strcmp(statement, "dcl_resource_texture1d") || !strcmp(statement, "dcl_resource_texture1darray"))
			{
				int slot = atoi(op2 + 1);
				if (!mTextureNames.count(slot))
					CreateRawFormat(strstr(statement, "array") ? "Texture1DArray" : "Texture1D", slot);
			}
			else if (!strcmp(statement, "dcl_resource_texture2d"))
			{
				if (op2[0] == 't')
				{
					int bufIndex = 0;
					if (sscanf_s(op2 + 1, "%d", &bufIndex) != 1)
					{
						logDecompileError("Error parsing texture register index: " + string(op2));
						return;
					}
					// Create if not existing.  e.g. if no ResourceBinding section in ASM.
					map<int, string>::iterator i = mTextureNames.find(bufIndex);
					if (i == mTextureNames.end())
					{
						CreateRawFormat("Texture2D", bufIndex);
					}
				}
			}
			else if (!strcmp(statement, "dcl_resource_texture2darray"))	// dcl_resource_texture2darray (float,float,float,float) t0
			{
				if (op2[0] == 't')
				{
					int bufIndex = 0;
					if (sscanf_s(op2 + 1, "%d", &bufIndex) != 1)
					{
						logDecompileError("Error parsing texture2darray register index: " + string(op2));
						return;
					}
					// Create if not existing.   e.g. if no ResourceBinding section in ASM.
					map<int, string>::iterator i = mTextureNames.find(bufIndex);
					if (i == mTextureNames.end())
					{
						CreateRawFormat("Texture2DArray", bufIndex);
					}
				}
			}
			else if (!strncmp(statement, "dcl_resource_texture2dms", strlen("dcl_resource_texture2dms")))	// dcl_resource_texture2dms(8) (float,float,float,float) t4
			{
				if (op2[0] == 't')
				{
					int bufIndex = 0;
					if (sscanf_s(op2 + 1, "%d", &bufIndex) != 1)
					{
						logDecompileError("Error parsing dcl_resource_texture2dms register index: " + string(op2));
						return;
					}
					int dim = 0;
					const char *count = strchr(statement, '(');
					if (count && sscanf_s(count, "(%d)", &dim) != 1)
					{
						logDecompileError("Error parsing dcl_resource_texture2dms array dimension: " + string(statement));
						return;
					}
					// Create if not existing.   e.g. if no ResourceBinding section in ASM.  Might need <f,x> variant for texturetype.
					map<int, string>::iterator i = mTextureNames.find(bufIndex);
					if (i == mTextureNames.end())
					{
						// Match first xx of (xx,xx,xx,xx)
						CreateRawFormat(strstr(statement, "array") ? "Texture2DMSArray" : "Texture2DMS", bufIndex, false, dim);
					}
				}
			}
			else if (!strcmp(statement, "dcl_resource_texture3d"))
			{
				if (op2[0] == 't')
				{
					int bufIndex = 0;
					if (sscanf_s(op2 + 1, "%d", &bufIndex) != 1)
					{
						logDecompileError("Error parsing texture register index: " + string(op2));
						return;
					}
					// Create if not existing.  e.g. if no ResourceBinding section in ASM.
					map<int, string>::iterator i = mTextureNames.find(bufIndex);
					if (i == mTextureNames.end())
					{
						CreateRawFormat("Texture3D", bufIndex);
					}
				}
			}
			else if (!strcmp(statement, "dcl_resource_texturecube"))
			{
				if (op2[0] == 't')
				{
					int bufIndex = 0;
					if (sscanf_s(op2 + 1, "%d", &bufIndex) != 1)
					{
						logDecompileError("Error parsing texture register index: " + string(op2));
						return;
					}
					// Create if not existing.  e.g. if no ResourceBinding section in ASM.
					map<int, string>::iterator i = mTextureNames.find(bufIndex);
					if (i == mTextureNames.end())
					{
						CreateRawFormat("TextureCube", bufIndex);
					}
				}
			}
			else if (!strcmp(statement, "dcl_resource_texturecubearray"))
			{
				if (op2[0] == 't')
				{
					int bufIndex = 0;
					if (sscanf_s(op2 + 1, "%d", &bufIndex) != 1)
					{
						logDecompileError("Error parsing texture register index: " + string(op2));
						return;
					}
					// Create if not existing.  e.g. if no ResourceBinding section in ASM.
					map<int, string>::iterator i = mTextureNames.find(bufIndex);
					if (i == mTextureNames.end())
					{
						CreateRawFormat("TextureCubeArray", bufIndex);
					}
				}
			}
			else if (!strcmp(statement, "dcl_resource_buffer"))		// dcl_resource_buffer (sint,sint,sint,sint) t2
			{
				if (op2[0] == 't')
				{
					int bufIndex = 0;
					if (sscanf_s(op2 + 1, "%d", &bufIndex) != 1)
					{
						logDecompileError("Error parsing texture register index: " + string(op2));
						return;
					}
					// Create if not existing.  e.g. if no ResourceBinding section in ASM.
					map<int, string>::iterator i = mTextureNames.find(bufIndex);
					if (i == mTextureNames.end())
					{
						CreateRawFormat("Buffer", bufIndex);
					}
				}
			}
			else if (!strcmp(statement, "{"))
			{
				// Declaration from 
				// dcl_immediateConstantBuffer { { 1.000000, 0, 0, 0},
				//                      { 0, 1.000000, 0, 0},
				//                      { 0, 0, 1.000000, 0},
				//                      { 0, 0, 0, 1.000000} }
				// Already emitted from the decoded declaration, including its full precision.
			}
			else if (isHull && !strcmp(statement, "hs_decls"))
			{
			}
			else if (isHull && (!strcmp(statement, "hs_control_point_phase") || !strcmp(statement, "hs_fork_phase") || !strcmp(statement, "hs_join_phase")))
			{
				if (inSubPhase)
				{
					if (mHullPhaseInstanced)
					{
						appendOutput("  }\n");
						appendOutput("  }\n");
						mHullPhaseInstanced = false;
					}
					else
					{
						appendOutput(hullPhaseDoWhile ? "  } while (false);\n" : "  }\n");
					}
					inSubPhase = false;
					hullPhaseDoWhile = false;
				}
				if (!strcmp(statement, "hs_control_point_phase"))
				{
					instructions = &shader->asPhase[HS_CTRL_POINT_PHASE].ppsInst[0];
					inst_count = instructions->size();
					iNr = 0;
					AnalyzeTempRegisters(shader, *instructions, &shader->asPhase[HS_CTRL_POINT_PHASE].ppsDecl[0]);
				}
				else
				{
					if (!mInHullPatchFunc)
					{
						if (!ctrlReturned && !mOutputAssignments.empty())
							appendOutput(mOutputAssignments.c_str());
						mOutputAssignments.clear();
						appendOutput(("}\n\n" + mHullPatchFuncHeader).c_str());
						mInHullPatchFunc = true;
						mIntegerOutputs.clear();
					}
					const bool isFork = !strcmp(statement, "hs_fork_phase");
					const uint32_t ph = isFork ? HS_FORK_PHASE : HS_JOIN_PHASE;
					const uint32_t idx = isFork ? forkIdx++ : joinIdx++;
					instructions = &shader->asPhase[ph].ppsInst[idx];
					const auto &decls = shader->asPhase[ph].ppsDecl[idx];
					inst_count = instructions->size();
					iNr = 0;
					AnalyzeTempRegisters(shader, *instructions, &decls);
					uint32_t count = 1;
					const OPCODE_TYPE countOp = isFork ? OPCODE_DCL_HS_FORK_PHASE_INSTANCE_COUNT : OPCODE_DCL_HS_JOIN_PHASE_INSTANCE_COUNT;
					for (const auto &d : decls)
						if (d.eOpcode == countOp && d.value.aui32HullPhaseInstanceInfo[1] > 1)
							count = d.value.aui32HullPhaseInstanceInfo[1];
					if (count > 1)
					{
						const char *idName = isFork ? "vForkInstanceID" : "vJoinInstanceID";
						appendOutput("  {\n");
						appendOutput(("  [unroll] for (uint " + string(idName) + " = 0; " + idName + " < " + to_string(count) + "; ++" + idName + ") {\n").c_str());
						mHullPhaseInstanced = true;
					}
					else
					{
						bool hasEarlyRet = false;
						for (size_t k = 0; k < inst_count; ++k)
						{
							if (((*instructions)[k].eOpcode == OPCODE_RET && k + 1 < inst_count) ||
								(*instructions)[k].eOpcode == OPCODE_RETC)
							{
								hasEarlyRet = true;
								break;
							}
						}
						if (hasEarlyRet)
						{
							appendOutput("  do {\n");
							hullPhaseDoWhile = true;
						}
						else
						{
							appendOutput("  {\n");
						}
						mHullPhaseInstanced = false;
					}
					inSubPhase = true;
				}
			}
			else if (!strcmp(statement, "dcl_indexrange"))
			{
				if (isHull) { NextLine(c, pos, size); continue; }
				int first = 0, count = 0;
				remapTarget(op1);
				if (sscanf_s(op1, "v%d", &first) != 1 || sscanf_s(op2, "%d", &count) != 1 || first < 0 || count <= 0 || first + count > 32)
				{
					logDecompileError("Unsupported index range: " + string(op1));
					return;
				}
				// The relative address includes the first register number.
				if (!indexedInputs)
				{
					appendOutput("  float4 v[32];\n");
					indexedInputs = true;
				}
				string assignments;
				for (int slot = first; slot < first + count; ++slot)
				{
					string mask = strchr(op1, '.') ? strchr(op1, '.') : ".xyzw";
					assignments += "  v[" + to_string(slot) + "]" + mask + " = v" + to_string(slot) + mask + ";\n";
				}
				mOutput.insert(mOutput.end(), assignments.begin(), assignments.end());
			}
			else if (!strcmp(statement, "dcl_indexableTemp"))
			{
				// Always returned 4, not actual index.  ToDo: likely not always float4.
				// format as: dcl_indexableTemp x0[40], 4
				int numIndex = 0;
				char varName[opcodeSize];
				sscanf_s(op1, "%[^[][%d]", varName, opcodeSize, &numIndex);
				const uint32_t xSlot = static_cast<uint32_t>(atoi(varName + 1));
				const char *elemType = mIntegerIndexableTemps.count(xSlot) ? "uint4" : "float4";
				if (shader->eShaderType == GEOMETRY_SHADER || NeedsArrayInitializer(*instructions, xSlot))
					sprintf(buffer, "%s%s %s[%d] = (%s[%d])0;\n", mHasSubroutines ? "static " : "  ", elemType, varName, numIndex, elemType, numIndex);
				else
					sprintf(buffer, "%s%s %s[%d];\n", mHasSubroutines ? "static " : "  ", elemType, varName, numIndex);
				if (mHasSubroutines)
				{
					const size_t len = strlen(buffer);
					mOutput.insert(mOutput.begin() + (mCodeStartPos - mSubroutineDeclBackOffset), buffer, buffer + len);
					mCodeStartPos += len;
				}
				else
					mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
			}
			else if (!strcmp(statement, "dcl_input"))
			{
				// Can have 'vCoverage' variable implicitly defined, 
				// not in input signature when reflection is stripped.
				if (shader->dx9Shader && !strcmp(op1, "vCoverage"))
				{
					char *pos = strstr(mOutput.data(), "void main(");
					while (*pos != 0x0a) pos++; pos++;
					sprintf(buffer, "  uint vCoverage : SV_Coverage,\n");
					mOutput.insert(mOutput.begin() + (pos - mOutput.data()), buffer, buffer + strlen(buffer));
				}
			}
			else if (!strcmp(statement, "dcl_temps"))
			{
				int numTemps = 0;
				sscanf_s(c + pos, "%s %d", statement, UCOUNTOF(statement), &numTemps);
				// FXC can still validate the dead path past a constant discard with /Od.
				bool initialize = shader->eShaderType == PIXEL_SHADER && any_of(instructions->begin(), instructions->end(),
					[](const Instruction &i) { return i.eOpcode == OPCODE_DISCARD && i.asOperands[0].eType == OPERAND_TYPE_IMMEDIATE32; });
				string floats, words, min16Floats, min10Floats;
				for (int i = 0; i < numTemps; ++i)
				{
					const uint8_t wm = wordLaneMask(static_cast<unsigned>(i));
					auto mpIt = minFloatTemps.find(static_cast<unsigned>(i));
					if (wm != 0xFu && mpIt != minFloatTemps.end())
					{
						string &dst = mpIt->second == OPERAND_MIN_PRECISION_FLOAT_16 ? min16Floats : min10Floats;
						if (!dst.empty()) dst += ",";
						dst += "r" + to_string(i);
						if (initialize) dst += " = 0";
					}
					else if (wm != 0xFu)
					{
						if (!floats.empty()) floats += ",";
						floats += "r" + to_string(i);
						if (initialize) floats += " = 0";
					}
					if (wm != 0u)
					{
						if (!words.empty()) words += ",";
						words += "r" + to_string(i) + (wm == 0xFu ? "" : "_u");
						if (initialize) words += " = 0";
					}
				}
				string declarations;
				const string prefix = mHasSubroutines ? "static " : "  ";
				if (!floats.empty()) declarations += prefix + "float4 " + floats + ";\n";
				if (!min16Floats.empty()) declarations += prefix + "min16float4 " + min16Floats + ";\n";
				if (!min10Floats.empty()) declarations += prefix + "min10float4 " + min10Floats + ";\n";
				if (!words.empty()) declarations += prefix + "uint4 " + words + ";\n";
				declarations += "\n";
				if (mHasSubroutines)
				{
					mOutput.insert(mOutput.begin() + (mCodeStartPos - mSubroutineDeclBackOffset), declarations.begin(), declarations.end());
					mCodeStartPos += declarations.size();
				}
				else
					mOutput.insert(mOutput.end(), declarations.begin(), declarations.end());
			}
			// For Geometry Shaders, e.g. dcl_stream m0  TODO: make it StreamN, add to varlist
			// For Geometry Shaders, e.g. dcl_maxout n
			else if (!strcmp(statement, "dcl_stream") || !strcmp(statement, "dcl_maxout") ||
				!strcmp(statement, "dcl_inputprimitive") || !strcmp(statement, "dcl_outputtopology") || !strcmp(statement, "dcl_gsinstances"))
			{
				// Write out original ASM, inline, for reference.
				// Move back to input section and output something close to right
				// WriteGeometrySignature now handles the declarations before the function body.
			}
			else if (!strncmp(statement, "dcl_", 4))
			{
				// Hateful strcmp logic is upside down, only output for ones we aren't already handling.
				if (strcmp(statement, "dcl_output") && 
					strcmp(statement, "dcl_output_siv") &&
					strcmp(statement, "dcl_thread_group") &&
					strcmp(statement, "dcl_input_siv") &&
					strcmp(statement, "dcl_input_sgv") &&
					strcmp(statement, "dcl_globalFlags") &&
					//strcmp(statement, "dcl_input_siv") && 
					strcmp(statement, "dcl_input_ps") && 
					strcmp(statement, "dcl_input_ps_sgv") &&
					strcmp(statement, "dcl_input_ps_siv") &&
					strcmp(statement, "dcl_input_control_point_count") &&
					strcmp(statement, "dcl_output_control_point_count") &&
					strcmp(statement, "dcl_tessellator_domain") &&
					strcmp(statement, "dcl_tessellator_partitioning") &&
					strcmp(statement, "dcl_tessellator_output_primitive") &&
					strcmp(statement, "dcl_hs_max_tessfactor") &&
					strcmp(statement, "dcl_hs_fork_phase_instance_count") &&
					strcmp(statement, "dcl_hs_join_phase_instance_count") &&
					strcmp(statement, "dcl_function_body") &&
					strcmp(statement, "dcl_function_table") &&
					strcmp(statement, "dcl_interface") &&
					strcmp(statement, "dcl_interface_dynamicindexed") &&
					!((shader->eShaderType == DOMAIN_SHADER || isHull) && !strcmp(statement, "dcl_input")))
				{
					// Other declarations, unforeseen.
					sprintf(buffer, "// Needs manual fix for instruction:\n");
					mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
					sprintf(buffer, "// unknown dcl_: ");
					mOutput.insert(mOutput.end(), buffer, buffer + strlen(buffer));
					ASMLineOut(c, pos, size);
				}
			}
			else if (!strcmp(statement, "dcl"))		//dx9 dcl vFace
			{
				// Ummm... why is this empty block here? Is this here
				// intentionally to avoid the next else block, or was it
				// forgotten about? -DSS
			}//dx9
			else
			{
				if (!instr)
				{
					logDecompileError("Unexpected instruction without decoded phase: " + string(statement));
					return;
				}
				if (shader->eShaderType == PIXEL_SHADER && (instr->eOpcode == OPCODE_LD_UAV_TYPED || instr->eOpcode == OPCODE_LD_UAV_TYPED_S ||
					((instr->eOpcode == OPCODE_LD_RAW || instr->eOpcode == OPCODE_LD_STRUCTURED ||
					  instr->eOpcode == OPCODE_LD_RAW_S || instr->eOpcode == OPCODE_LD_STRUCTURED_S) &&
					instr->asOperands[instr->ui32NumOperands - 1].eType == OPERAND_TYPE_UNORDERED_ACCESS_VIEW)))
					readUAV = true;
				if (splitStore && iNr == splitStore)
				{
					appendOutput("  }\n");
					appendOutput(("  if (_write" + to_string(splitStore) + ") {\n").c_str());
					splitStore = 0;
				}
				if (!mInSubroutine && !mOutputAssignments.empty() && shader->eShaderType != GEOMETRY_SHADER && instr->eOpcode == OPCODE_RET)
				{
					appendOutput(mOutputAssignments.c_str());
					if (isHull && !mInHullPatchFunc && instr->eOpcode == OPCODE_RET)
						ctrlReturned = true;
				}
				// Only fold AND into a select while the preceding comparison still defines the mask.
				if (instr->eOpcode != OPCODE_AND)
					mBooleanRegisters.clear();
				currentInstIndex = iNr;
				const OPERAND_MIN_PRECISION dstPrec = instr->ui32NumOperands ? instr->asOperands[0].eMinPrecision : OPERAND_MIN_PRECISION_DEFAULT;
				const bool mpFloat = isMinPrecFloat(dstPrec);
				const bool mpInt = isMinPrecInt(dstPrec);
				const bool mpSigned = dstPrec == OPERAND_MIN_PRECISION_SINT_16;
				auto mpF = [&](char *s, const Operand &o, const string &w) {
					return mpFloat ? wrapMinPrec(ci(s), o, dstPrec, w) : ci(s);
				};
				auto mpFOut = [&](const string &expr, const string &w) {
					return mpFloat ? "(" + minPrecType(dstPrec, w) + ")(" + expr + ")" : expr;
				};
				auto mpI = [&](char *s, const Operand &o, bool isSigned, const string &w) {
					const bool useSigned = mpInt ? mpSigned : isSigned;
					const string conv = useSigned ? ci(convertToInt(s)) : ci(convertToUInt(s));
					return mpInt ? wrapMinPrec(conv, o, dstPrec, w) : conv;
				};
				auto mpIntOut = [&](const string &expr, const string &w) {
					return mpInt ? "(" + string(mpSigned ? "int" : "uint") + w + ")(" + expr + ")" : expr;
				};
				switch (instr->eOpcode)
				{

					case OPCODE_ITOF:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						{
							const string expr = mpFOut(ci(convertToInt(op2)), swizCount(op1));
							sprintf(buffer, "  %s = %s;\n", writeTarget(op1), (instr->bSaturate ? "saturate(" + expr + ")" : expr).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					case OPCODE_UTOF:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						{
							const string expr = mpFOut(ci(convertToUInt(op2)), swizCount(op1));
							sprintf(buffer, "  %s = %s;\n", writeTarget(op1), (instr->bSaturate ? "saturate(" + expr + ")" : expr).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_MOV:
						remapTarget(op1);
						if (instr->ui32NumOperands >= 2 && instr->asOperands[1].eType == OPERAND_TYPE_THIS_POINTER)
						{
							sprintf(buffer, "  %s = 0;\n", writeTarget(op1));
							appendOutput(buffer);
							removeBoolean(op1);
							break;
						}
						if (!instr->bSaturate && hasSubnormalLiteral(instr->asOperands[1]))
						{
							const Operand &dst = instr->asOperands[0];
							const uint8_t dmask = destLaneMask(dst);
							if ((dst.eType == OPERAND_TYPE_TEMP && (wordLaneMask(dst.ui32RegisterNumber) & dmask) == dmask) ||
								(dst.eType == OPERAND_TYPE_INDEXABLE_TEMP && dst.iIndexDims == 2 && mIntegerIndexableTemps.count(dst.aui32ArraySizes[0])) ||
								(dst.eType == OPERAND_TYPE_OUTPUT && mIntegerOutputs.count(dst.ui32RegisterNumber)))
							{
								applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
								sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), convertToUInt(op2));
								appendOutput(buffer);
								removeBoolean(op1);
								break;
							}
							if (!mRuntimeInput.empty())
							{
								// Keep FXC from folding an integer constant through a denormal float.
								// The XOR is always zero and disappears after constant propagation.
								applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
								sprintf(buffer, "  %s = asfloatbits(%s ^ (%s ^ %s));\n", writeTarget(op1), convertToUInt(op2), mRuntimeInput.c_str(), mRuntimeInput.c_str());
								appendOutput(buffer);
								removeBoolean(op1);
								break;
							}
						}
						if (mpInt && !instr->bSaturate)
						{
							applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
							const string w = swizCount(op1);
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(mpI(op2, instr->asOperands[1], mpSigned, w), w).c_str());
							appendOutput(buffer);
							removeBoolean(op1);
							break;
						}
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]), false, true);
						if (!instr->bSaturate)
							sprintf(buffer, "  %s = %s;\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						else
							sprintf(buffer, "  %s = saturate(%s);\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						appendOutput(buffer);
						if (op1[0] == 'o')
						{
							char *dotPos = strchr(op1, '.'); if (dotPos) *dotPos = 0;
							if (!dotPos || dotPos[1] == 'x')
								mOutputRegisterValues[op1] = op2;
						}
						removeBoolean(op1);
						break;

					case OPCODE_RCP:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						if (!instr->bSaturate)
							sprintf(buffer, "  %s = rcp(%s);\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						else
							sprintf(buffer, "  %s = saturate(rcp(%s));\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						appendOutput(buffer);
						break;

					case OPCODE_NOT:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						{
							const string w = swizCount(op1);
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut("~" + mpI(op2, instr->asOperands[1], true, w), w).c_str());
						}
						appendOutput(buffer);
						break;

					case OPCODE_INEG:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						{
							const string w = swizCount(op1);
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut("-(" + mpI(op2, instr->asOperands[1], true, w) + ")", w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_F32TOF16:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						sprintf(buffer, "  %s = asfloatbits(f32tof16(%s));\n", writeTarget(op1), ci(op2).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_F16TOF32:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						{
							const string expr = mpFOut("f16tof32(" + ci(convertToUInt(op2)) + ")", swizCount(op1));
							sprintf(buffer, "  %s = %s;\n", writeTarget(op1), (instr->bSaturate ? "saturate(" + expr + ")" : expr).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_FRC:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						if (!instr->bSaturate)
							sprintf(buffer, "  %s = frac(%s);\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						else
							sprintf(buffer, "  %s = saturate(frac(%s));\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_MUL:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]), false, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2]), false, true);
						mMulOperand = op3; mMulOperand2 = op2; mMulTarget = op1;
						{
							const string w = swizCount(op1);
							const string expr = mpF(op3, instr->asOperands[2], w) + " * " + mpF(op2, instr->asOperands[1], w);
							if (!instr->bSaturate)
								sprintf(buffer, "  %s = %s;\n", writeTarget(op1), expr.c_str());
							else
								sprintf(buffer, "  %s = saturate(%s);\n", writeTarget(op1), expr.c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_IMUL:
					case OPCODE_UMUL:
					case OPCODE_UADDC:
					case OPCODE_USUBB:
					{
						remapTarget(op1);
						remapTarget(op2);
						const bool multiply = instr->eOpcode == OPCODE_IMUL || instr->eOpcode == OPCODE_UMUL;
						char *result = multiply ? op2 : op1;
						char *extra = multiply ? op1 : op2;
						const bool hasResult = strcmp(result, "null") != 0;
						const bool hasExtra = strcmp(extra, "null") != 0;
						const char *symbol = multiply ? "*" : instr->eOpcode == OPCODE_UADDC ? "+" : "-";
						if (hasExtra)
						{
							// Save the high word or carry before either destination overwrites a source.
							strcpy_s(op13, op3);
							strcpy_s(op14, op4);
							applySwizzle(extra, fixImm(op13, instr->asOperands[2], true), true);
							applySwizzle(extra, fixImm(op14, instr->asOperands[3], true), true);
							string type = "uint" + swizCount(extra);
							appendOutput("  {\n");
							sprintf(buffer, "  %s _a = %s, _b = %s;\n", type.c_str(), ci(convertToUInt(op13)).c_str(), ci(convertToUInt(op14)).c_str());
							appendOutput(buffer);
							if (multiply)
							{
								// Split into 16-bit halves so all intermediate products fit in 32 bits.
								sprintf(buffer, "  %s _lo = (_a & 65535u) * (_b & 65535u);\n", type.c_str());
								appendOutput(buffer);
								sprintf(buffer, "  %s _mid = (_a >> 16) * (_b & 65535u) + (_lo >> 16);\n", type.c_str());
								appendOutput(buffer);
								sprintf(buffer, "  %s _high = (_a >> 16) * (_b >> 16) + (_mid >> 16) + (((_mid & 65535u) + (_a & 65535u) * (_b >> 16)) >> 16);\n", type.c_str());
								appendOutput(buffer);
								if (instr->eOpcode == OPCODE_IMUL)
								{
									sprintf(buffer, "  _high -= (asint(_a) < 0 ? _b : 0u) + (asint(_b) < 0 ? _a : 0u);\n");
									appendOutput(buffer);
								}
							}
						}
						if (hasResult)
						{
							applySwizzle(result, fixImm(op3, instr->asOperands[2], true), true);
							applySwizzle(result, fixImm(op4, instr->asOperands[3], true), true);
							sprintf(buffer, "  %s = asfloatbits(%s %s %s);\n", writeTarget(result), ci(convertToUInt(op3)).c_str(), symbol, ci(convertToUInt(op4)).c_str());
							appendOutput(buffer);
						}
						if (hasExtra)
						{
							const char *value = multiply ? "_high" : instr->eOpcode == OPCODE_UADDC ? "_a + _b < _a ? 1u : 0u" : "_a < _b ? 1u : 0u";
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(extra), value);
							appendOutput(buffer);
							appendOutput("  }\n");
						}
						removeBoolean(op1);
						removeBoolean(op2);
						break;
					}

					case OPCODE_DIV:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]), false, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2]), false, true);
						{
							const string w = swizCount(op1);
							const string expr = mpF(op2, instr->asOperands[1], w) + " / " + mpF(op3, instr->asOperands[2], w);
							if (!instr->bSaturate)
								sprintf(buffer, "  %s = %s;\n", writeTarget(op1), expr.c_str());
							else
								sprintf(buffer, "  %s = saturate(%s);\n", writeTarget(op1), expr.c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

						// UDIV instruction also could damage the original register before finishing, giving wrong results. 
						// e.g. udiv r0.x, r1.x, r0.x, r0.y
						// variant: udiv null, r1.xy, r3.zwzz, r2.zwzz
						// To fix this, we are using the temp variables declared at the top. 
						// expected output:
						//   uiDest.x = (uint)r0.x / (uint)r0.y;
						//   r1.x = (uint)r0.x % (uint)r0.y;
						//   r0.x = uiDest.x;
						//
						// This will swizzle based on either op1 or op2, as long as it's not null.  It's not clear whether
						// the swizzle is allowed to vary for each half of the instruction, like xy for /, zw for %.  
						// To allow for that, we'll set the temp registers with full swizzle, then only use the specific
						// parts required for each half, as the safest approach.  Might not generate udiv though.
						// Also removed saturate code, because udiv does not specify that.
						// Creates operand copies to applySwizzle to unchanged operands, as constant l values are otherwise damaged.
					case OPCODE_UDIV:
					{
						remapTarget(op1);
						remapTarget(op2);
						string type = "uint" + swizCount(op1);
						char *divSwiz = op1;
						char *remSwiz = op2;
						strcpy_s(op13, opcodeSize, op3);
						strcpy_s(op14, opcodeSize, op4);

						if (instr->asOperands[0].eType != OPERAND_TYPE_NULL)
						{
							applySwizzle(divSwiz, fixImm(op13, instr->asOperands[2], true), true);
							applySwizzle(divSwiz, fixImm(op14, instr->asOperands[3], true), true);
							convertToUInt(op13);
							convertToUInt(op14);

							appendOutput("  {\n");
							// DXBC defines both results as UINT_MAX for a zero divisor.
							sprintf(buffer, "  %s _quotient = %s ? %s / max(%s, 1u) : ~0u;\n", type.c_str(), ci(op14).c_str(), ci(op13).c_str(), ci(op14).c_str());
							appendOutput(buffer);
						}
						if (instr->asOperands[1].eType != OPERAND_TYPE_NULL)
						{
							applySwizzle(remSwiz, fixImm(op3, instr->asOperands[2], true), true);
							applySwizzle(remSwiz, fixImm(op4, instr->asOperands[3], true), true);
							convertToUInt(op3);
							convertToUInt(op4);

							sprintf(buffer, "  %s = asfloatbits(%s ? %s %% max(%s, 1u) : ~0u);\n", writeTarget(op2), ci(op4).c_str(), ci(op3).c_str(), ci(op4).c_str());
							appendOutput(buffer);
						}
						if (instr->asOperands[0].eType != OPERAND_TYPE_NULL)
						{
							sprintf(buffer, "  %s = asfloatbits(_quotient);\n", writeTarget(op1));
							appendOutput(buffer);
							appendOutput("  }\n");
						}
						removeBoolean(op1);
						removeBoolean(op2);
						break;
					}

					case OPCODE_ADD:
						// OPCODE_ADD is 0. Therefore, it is possible for us to
						// arrive here if the line has simply not been parsed.
						// Let's make sure we are actually parsing an 'add' before
						// we go any further. Only check first three characters
						// since we still want add_sat to parse.
						if (strncmp(statement, "add", 3)) {
							logDecompileError("No opcode: " + string(statement));
							return;
						}

						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]), false, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2]), false, true);
						{
							const string w = swizCount(op1);
							const string expr = addExpr(mpF(op3, instr->asOperands[2], w), mpF(op2, instr->asOperands[1], w));
							if (!instr->bSaturate) {
								sprintf(buffer, "  %s = %s;\n", writeTarget(op1), expr.c_str());
							} else {
								sprintf(buffer, "  %s = saturate(%s);\n", writeTarget(op1), expr.c_str());
							}
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

						// IADD is apparently used by the fxc compiler in some cases like an AND operation.
						// After boolean operations, it will sum up two boolean operators. Since we are now
						// passing -1:0 instead of 1:0, it should work to just do the IADD operation, respecting
						// any negation the source applies. A common sequence, compiler trick is:
						//  lt r0.y, l(0.000000), r0.x
						//  lt r0.x, r0.x, l(0.000000)
						//  iadd r0.x, r0.x, -r0.y
						//  itof r0.x, r0.x
						//  mul r0.xyz, r0.xxxx, r1.xzwx
					case OPCODE_IADD:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = addExpr(mpI(op2, instr->asOperands[1], true, w), mpI(op3, instr->asOperands[2], true, w));
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

						// AND opcodes were generating bad code, as the hex constants were being converted badly.
						// The most common case was 0x3f800000 being converted directly to integer decimal of 1065353216, instead
						// of the most likely answer of floating point 1.0f.
						// This also happened for conversion of Pi.
						// There are bitmasks used for AND, and those need to stay as Hex constants.
						// But anything used after IF statements/booleans, needs to be converted as float.
						// Rather than modify applySwizzle for this single opcode, it makes more sense to convert them here,
						// if they are to be used in boolean operations.  We make a copy of the incoming operands, so that we
						// can applySwizzle in order to be able to look up isBoolean properly.  Can be r3.xxxy, and becomes r3.xy.
						// That applySwizzle damages constants though, so if we are boolean, we'll use the original l() value.
					case OPCODE_AND:
						remapTarget(op1);
						strcpy(op12, op2);
						strcpy(op13, op3);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						if ((isBoolean(op2) && instr->asOperands[2].eType == OPERAND_TYPE_IMMEDIATE32 && !hasSubnormalLiteral(instr->asOperands[2]) && !hasSignMask(instr->asOperands[2])) ||
							(isBoolean(op3) && instr->asOperands[1].eType == OPERAND_TYPE_IMMEDIATE32 && !hasSubnormalLiteral(instr->asOperands[1]) && !hasSignMask(instr->asOperands[1])))
						{
							applySwizzle(op1, fixImm(op12, instr->asOperands[1]), false, true);
							applySwizzle(op1, fixImm(op13, instr->asOperands[2]), false, true);
							char *cmp = isBoolean(op2) ? op12 : op13;
							char *arg = isBoolean(op2) ? op13 : op12;
							sprintf(buffer, "  %s = asuint(%s) ? %s : 0.0;\n", writeTarget(op1), ci(cmp).c_str(), ci(arg).c_str());
							appendOutput(buffer);
						}
						else
						{
							const string w = swizCount(op1);
							const string expr = mpI(op2, instr->asOperands[1], true, w) + " & " + mpI(op3, instr->asOperands[2], true, w);
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
							appendOutput(buffer);
						}
						removeBoolean(op1);
						break;

					case OPCODE_OR:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = mpI(op2, instr->asOperands[1], true, w) + " | " + mpI(op3, instr->asOperands[2], true, w);
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						break;

					case OPCODE_XOR:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = mpI(op2, instr->asOperands[1], true, w) + " ^ " + mpI(op3, instr->asOperands[2], true, w);
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						break;

						// Curiously enough, the documentation for ISHR and ISHL is wrong, and documents the parameters backwards.
						// http://msdn.microsoft.com/en-us/library/windows/desktop/hh447145(v=vs.85).aspx
						// This was proven by looking at actual game ASM, and trying to make the HLSL match the generated ASM.
						// It is the C standard of: shift-expression << additive-expression 
						// So, we need op2 as the Shift-Expression, op3 as the # of bits to shift.
					case OPCODE_ISHR:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = mpI(op2, instr->asOperands[1], true, w) + " >> " + mpI(op3, instr->asOperands[2], true, w);
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_ISHL:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = mpI(op2, instr->asOperands[1], false, w) + " << " + mpI(op3, instr->asOperands[2], true, w);
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

						// USHR appears to be documented correctly.
						// But this code was still backwards.
					case OPCODE_USHR:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = mpI(op2, instr->asOperands[1], false, w) + " >> " + mpI(op3, instr->asOperands[2], false, w);
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

						// Newly found in CS for Prey
					case OPCODE_COUNTBITS:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						sprintf(buffer, "  %s = asfloatbits(countbits(%s));\n", writeTarget(op1), ci(convertToUInt(op2)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;

						// Add the Firstbit ops, because now Just Cause 3 uses them.
						// firstbit{_hi|_lo|_shi} dest[.mask], src0[.swizzle]
					case OPCODE_FIRSTBIT_HI:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						convertToUInt(op2);
						sprintf(buffer, "  %s = asfloatbits(firstbithigh(%s) == 0xffffffffu ? 0xffffffffu : 31u - firstbithigh(%s));\n", writeTarget(op1), ci(op2).c_str(), ci(op2).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					case OPCODE_FIRSTBIT_LO:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						sprintf(buffer, "  %s = asfloatbits(firstbitlow(%s));\n", writeTarget(op1), ci(convertToUInt(op2)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					case OPCODE_FIRSTBIT_SHI:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						convertToInt(op2);
						sprintf(buffer, "  %s = asfloatbits(firstbithigh(%s) == 0xffffffffu ? 0xffffffffu : 31u - firstbithigh(%s));\n", writeTarget(op1), ci(op2).c_str(), ci(op2).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;

						// Code generation for this weird instruction is tuned to indent the way we want, 
						// and still look like a single instruction.  Still has weird indent in middle of instruction,
						// but it seems more valuable to have it be a single line.
						//
						// Meh, you think this is weird? Looks like a less powerful version of rlwinm to me
					case OPCODE_UBFE:
					case OPCODE_IBFE:
					{
						// Instruction for sign extending field extraction. Used in new versions of Dolphin
						// ibfe r0.xyzw, l(24, 24, 24, 24), l(0, 0, 0, 0), cb0[12].xyzw
						remapTarget(op1);
						removeBoolean(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);	// width
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true); // offset
						applySwizzle(op1, fixImm(op4, instr->asOperands[3], true), true);
						// FIXME: May need fixup for read from constant buffer of unidentified type?
						// Keep the extraction vectorized. All lanes read the original register.
						string type = "uint" + swizCount(op1);
						appendOutput("  {\n");
						sprintf(buffer, "  %s _offset = %s & 31u, _width = min(%s & 31u, 32u - _offset);\n",
							type.c_str(), ci(convertToUInt(op3)).c_str(), ci(convertToUInt(op2)).c_str());
						appendOutput(buffer);
						if (instr->eOpcode == OPCODE_IBFE)
						{
							// Use a signed right shift to sign-extend the selected bits.
							sprintf(buffer, "  %s = asfloatbits(_width ? (asint(%s << ((32u - _offset - _width) & 31u)) >> asint((32u - _width) & 31u)) : 0);\n",
								writeTarget(op1), ci(convertToUInt(op4)).c_str());
						}
						else
						{
							sprintf(buffer, "  %s = asfloatbits((%s >> _offset) & ((1u << _width) - 1u));\n",
								writeTarget(op1), ci(convertToUInt(op4)).c_str());
						}
						appendOutput(buffer);
						appendOutput("  }\n");
						break;
					}

					case OPCODE_BFREV:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						sprintf(buffer, "  %s = asfloatbits(reversebits(%s));\n", writeTarget(op1), ci(convertToUInt(op2)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_EXP:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						if (!instr->bSaturate)
							sprintf(buffer, "  %s = exp2(%s);\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						else
							sprintf(buffer, "  %s = saturate(exp2(%s));\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_LOG:
					{
						const int lookahead = 6;
						if (shader->dx9Shader && (iNr + lookahead < inst_count)) // FIXME: This is actually a lookahead code path and may not be DX9 specific
						{
							Instruction * nextIns[lookahead];
							for (int i = 0; i < lookahead; i++)
							{
								nextIns[i] = &(*instructions)[iNr + i + 1];
							}

							if (nextIns[0]->eOpcode == OPCODE_LOG && nextIns[1]->eOpcode == OPCODE_LOG && nextIns[2]->eOpcode == OPCODE_MUL &&
								nextIns[3]->eOpcode == OPCODE_EXP && nextIns[4]->eOpcode == OPCODE_EXP && nextIns[5]->eOpcode == OPCODE_EXP &&
								instr->asOperands[1].ui32RegisterNumber == nextIns[0]->asOperands[1].ui32RegisterNumber &&
								nextIns[0]->asOperands[1].ui32RegisterNumber == nextIns[1]->asOperands[1].ui32RegisterNumber)
							{
								string op1Str;
								string op3Str;

								//read next instruction
								for (int i = 0; i < lookahead; i++)
								{
									while (c[pos] != 0x0a && pos < size) pos++; pos++;

									if (ReadStatement(c + pos) < 1)
									{
										logDecompileError("Error parsing statement: " + string(c + pos, min(size - pos, size_t(80))));
										return;
									}

									if (i == 2)
									{
										op1Str = op1;
										applySwizzle(op1, op3);
										op3Str = op3;
									}
								}

								sprintf(buffer, "  r%d.%s%s%s = pow(r%d.%s%s%s, %s);\n", nextIns[3]->asOperands[0].ui32RegisterNumber, GetComponentStrFromInstruction(nextIns[3], 0).c_str(),
									GetComponentStrFromInstruction(nextIns[4], 0).c_str(), GetComponentStrFromInstruction(nextIns[5], 0).c_str(),
									instr->asOperands[1].ui32RegisterNumber, GetComponentStrFromInstruction(instr, 1).c_str(), GetComponentStrFromInstruction(nextIns[0], 1).c_str(),
									GetComponentStrFromInstruction(nextIns[1], 1).c_str(), op3Str.c_str());

								appendOutput(buffer);

								while (c[pos] != 0x0a && pos < size) pos++; pos++;
								mLastStatement = nextIns[5];
								iNr += lookahead + 1;
								continue;
							}
						}

						remapTarget(op1);
						applySwizzle(op1, op2);
						if (!instr->bSaturate)
							sprintf(buffer, "  %s = log2(%s);\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						else
							sprintf(buffer, "  %s = saturate(log2(%s));\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					}

						// Opcodes for Sqrt, Min, Max, IMin, IMax all were using a 'statement' that is parsed
						// from the text ASM.  This did not match the Mov, or Add or other opcodes, and was
						// generating errors when we'd see 'max_sat'.  Anything with saturation added of these
						// 5 could generate an error.
						// This fix removes the dependency on 'statement', and codes the generated HLSL line directly.
						// We are guessing, but it appears that this was a left-over from a conversion to using the
						// James-Jones opcode parser as the primary parser.
					case OPCODE_SQRT:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						if (!instr->bSaturate)
							sprintf(buffer, "  %s = sqrt(%s);\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						else
							sprintf(buffer, "  %s = saturate(sqrt(%s));\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;

						// Minor tweak, but if we reverse the order of Min/Max parameters here, the
						// recompile comes out identical.
					case OPCODE_MIN:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]), false, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2]), false, true);
						{
							const string w = swizCount(op1);
							const string expr = "min(" + mpF(op3, instr->asOperands[2], w) + ", " + mpF(op2, instr->asOperands[1], w) + ")";
							if (!instr->bSaturate)
								sprintf(buffer, "  %s = %s;\n", writeTarget(op1), expr.c_str());
							else
								sprintf(buffer, "  %s = saturate(%s);\n", writeTarget(op1), expr.c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

						// Missing opcode for UMin, used in Dragon Age
					case OPCODE_UMIN:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = "min(" + mpI(op3, instr->asOperands[2], false, w) + ", " + mpI(op2, instr->asOperands[1], false, w) + ")";
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

						// Missing opcode for UMax, used in Witcher3
					case OPCODE_UMAX:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = "max(" + mpI(op3, instr->asOperands[2], false, w) + ", " + mpI(op2, instr->asOperands[1], false, w) + ")";
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

						// Add remaining atomic ops, we see atomic_or in Song of the Deep.
						// Needs an unclear manual fix, but better than not generating any HLSL at all.
						// Opcodes found in Witcher3 Compute Shader, manual fix needed.
					case OPCODE_IMM_ATOMIC_ALLOC:
					case OPCODE_IMM_ATOMIC_CONSUME:
					{
						remapTarget(op1);
						const string &name = mUAVNames[instr->asOperands[1].ui32RegisterNumber];
						string method = instr->eOpcode == OPCODE_IMM_ATOMIC_ALLOC ? ".IncrementCounter()" : ".DecrementCounter()";
						writeTextureResult(*instr, name + method, true);
						break;
					}
					case OPCODE_ATOMIC_AND:
					case OPCODE_ATOMIC_OR:
					case OPCODE_ATOMIC_XOR:
					case OPCODE_ATOMIC_CMP_STORE:
					case OPCODE_ATOMIC_IADD:
					case OPCODE_ATOMIC_IMAX:
					case OPCODE_ATOMIC_IMIN:
					case OPCODE_ATOMIC_UMAX:
					case OPCODE_ATOMIC_UMIN:
					case OPCODE_IMM_ATOMIC_IADD:
					case OPCODE_IMM_ATOMIC_AND:
					case OPCODE_IMM_ATOMIC_OR:
					case OPCODE_IMM_ATOMIC_XOR:
					case OPCODE_IMM_ATOMIC_EXCH:
					case OPCODE_IMM_ATOMIC_CMP_EXCH:
					case OPCODE_IMM_ATOMIC_IMAX:
					case OPCODE_IMM_ATOMIC_IMIN:
					case OPCODE_IMM_ATOMIC_UMAX:
					case OPCODE_IMM_ATOMIC_UMIN:
					{
						remapTarget(op1);
						OPCODE_TYPE opcode = instr->eOpcode;
						bool immediate = opcode >= OPCODE_IMM_ATOMIC_IADD && opcode <= OPCODE_IMM_ATOMIC_UMIN;
						int first = immediate ? 1 : 0;
						char *reg = immediate ? op2 : op1;
						char *addr = immediate ? op3 : op2;
						int slot = instr->asOperands[first].ui32RegisterNumber;
						bool shared = reg[0] == 'g';
						string name = shared ? "g" + to_string(slot) : mUAVNames[slot];
						string type = shared ? mGroupSharedTypes[slot] : mUAVType[slot];
						bool raw = type.find("ByteAddressBuffer") != string::npos;
						bool structured = type.find("StructuredBuffer") != string::npos;
						bool signedTarget = type.find("<int") != string::npos
							|| (shared ? mSignedAtomicTGSM.count(slot) != 0 : (!raw && mSignedAtomicUAVs.count(slot) != 0));
						bool signedValue = signedTarget || opcode == OPCODE_ATOMIC_IMIN || opcode == OPCODE_ATOMIC_IMAX
							|| opcode == OPCODE_IMM_ATOMIC_IMIN || opcode == OPCODE_IMM_ATOMIC_IMAX;
						string method;
						switch (opcode)
						{
							case OPCODE_ATOMIC_AND: case OPCODE_IMM_ATOMIC_AND: method = "InterlockedAnd"; break;
							case OPCODE_ATOMIC_OR: case OPCODE_IMM_ATOMIC_OR: method = "InterlockedOr"; break;
							case OPCODE_ATOMIC_XOR: case OPCODE_IMM_ATOMIC_XOR: method = "InterlockedXor"; break;
							case OPCODE_ATOMIC_IADD: case OPCODE_IMM_ATOMIC_IADD: method = "InterlockedAdd"; break;
							case OPCODE_ATOMIC_UMAX: case OPCODE_IMM_ATOMIC_UMAX:
							case OPCODE_ATOMIC_IMAX: case OPCODE_IMM_ATOMIC_IMAX: method = "InterlockedMax"; break;
							case OPCODE_ATOMIC_UMIN: case OPCODE_IMM_ATOMIC_UMIN:
							case OPCODE_ATOMIC_IMIN: case OPCODE_IMM_ATOMIC_IMIN: method = "InterlockedMin"; break;
							case OPCODE_ATOMIC_CMP_STORE: method = "InterlockedCompareStore"; break;
							case OPCODE_IMM_ATOMIC_CMP_EXCH: method = "InterlockedCompareExchange"; break;
							case OPCODE_IMM_ATOMIC_EXCH: method = "InterlockedExchange"; break;
						}

						// Structured atomics pack the element index and byte offset into one operand.
						auto resolvedIt = mResolvedAtomicByteOff.find(instr);
						string target;
						if (structured)
						{
							strcpy_s(op15, addr);
							string element = textureOperand(addr, instr->asOperands[first + 1], ".x", true);
							string offset = textureOperand(op15, instr->asOperands[first + 1], ".y", true);
							target = name + "[" + element + "]";
							ResourceBinding *bindInfo = nullptr;
							ConstantBuffer *layout = nullptr;
							if (!shared && !mWordBuffers.count({ RGROUP_UAV, static_cast<uint32_t>(slot) }) &&
								resolvedIt != mResolvedAtomicByteOff.end() &&
								GetResourceFromBindingPoint(RGROUP_UAV, slot, shader->sInfo, &bindInfo) &&
								shader->sInfo->aui32ResourceMap[RGROUP_UAV].count(bindInfo->ui32BindPoint))
							{
								GetConstantBufferFromBindingPoint(RGROUP_UAV, bindInfo->ui32BindPoint, shader->sInfo, &layout);
							}
							if (layout && !layout->asVars.empty())
							{
								uint32_t byteOff = resolvedIt->second;
								ShaderVarType *var = &layout->asVars[0].sType;
								uint32_t swiz = (byteOff % 16) / 4;
								int32_t index = -1, rebase = -1;
								if (var->Class != SVC_STRUCT || GetShaderVarFromOffset(byteOff / 16, &swiz, layout, &var, &index, &rebase))
								{
									target += structuredMember(var, byteOff);
									signedValue = (var->Type == SVT_INT);
								}
								else
								{
									logDecompileError("Cannot identify atomic member of " + name);
									break;
								}
							}
							else if (!shared && mPerFieldWordUAVs.count(static_cast<uint32_t>(slot)) &&
								resolvedIt != mResolvedAtomicByteOff.end())
							{
								const uint32_t wordIdx = resolvedIt->second / 4u;
								target += ".f" + to_string(wordIdx);
								signedValue = mSignedAtomicWordOffsets[static_cast<uint32_t>(slot)].count(wordIdx) != 0;
							}
							else if (shared && mPerFieldWordTGSM.count(static_cast<uint32_t>(slot)) &&
								resolvedIt != mResolvedAtomicByteOff.end())
							{
								const uint32_t wordIdx = resolvedIt->second / 4u;
								target += ".f" + to_string(wordIdx);
								signedValue = mSignedAtomicTGSMWordOffsets[static_cast<uint32_t>(slot)].count(wordIdx) != 0;
							}
							else if (shared || type.find("<" + name.substr(0, name.find('[')) + "_t>") != string::npos)
								target += ".val[(" + offset + ") >> 2]";
							else if (integerTexture(type))
							{
								if (textureElementWidth(type) > 1)
									target += "[(" + offset + ") >> 2]";
							}
							else
							{
								logDecompileError("Cannot identify atomic member of " + name);
								break;
							}
						}
						else
						{
							string address = textureOperand(addr, instr->asOperands[first + 1], textureMask(type), true);
							if (raw && !shared)
							{
								method = name + "." + method;
								target = address;
							}
							else if (raw && mPerFieldWordTGSM.count(static_cast<uint32_t>(slot)) &&
								resolvedIt != mResolvedAtomicByteOff.end())
							{
								const uint32_t wordIdx = resolvedIt->second / 4u;
								target = name + ".f" + to_string(wordIdx);
								signedValue = mSignedAtomicTGSMWordOffsets[static_cast<uint32_t>(slot)].count(wordIdx) != 0;
							}
							else if (raw)
								target = name + "[(" + address + ") >> 2]";
							else
							{
								target = name + "[" + address + "]";
								if (textureElementWidth(type) > 1)
									target += ".x";
							}
						}

						string args = target;
						char *arguments[] = { op1, op2, op3, op4, op5 };
						for (int i = first + 2; i < (int)instr->ui32NumOperands; ++i)
						{
							char *arg = arguments[i];
							applySwizzle(".x", fixImm(arg, instr->asOperands[i], true), true);
							args += ", " + ci(signedValue ? convertToInt(arg) : convertToUInt(arg));
						}
						if (immediate)
						{
							appendOutput("  {\n");
							appendOutput(signedValue ? "  int _original;\n" : "  uint _original;\n");
							args += ", _original";
						}
						appendOutput(("  " + method + "(" + args + ");\n").c_str());
						if (immediate)
						{
							if (strcmp(op1, "null"))
								writeTextureResult(*instr, "_original", true);
							appendOutput("  }\n");
						}
						break;
					}


					case OPCODE_MAX:
					{
						const int lookahead = 1;
						if (shader->dx9Shader && (iNr + lookahead < inst_count)) // FIXME: This is actually a lookahead code path and may not be DX9 specific
						{
							Instruction * nextIns = &(*instructions)[iNr + 1];
							if (nextIns->eOpcode == OPCODE_MAD &&
								IsInstructionOperandSame(instr, 3, nextIns, 3, GetComponentStrFromInstruction(instr, 0).c_str(), GetComponentStrFromInstruction(nextIns, 0).c_str()) == 2 &&
								IsInstructionOperandSame(instr, 0, nextIns, 2, NULL, GetComponentStrFromInstruction(nextIns, 0).c_str()) == 1)
							{
								applySwizzle(op1, op2);
								applySwizzle(op1, op3);

								char y[opcodeSize];
								sprintf_s(y, opcodeSize, "%s * %s", op2, op3);

								//read next instruction
								for (int i = 0; i < lookahead; i++)
								{
									while (c[pos] != 0x0a && pos < size) pos++; pos++;

									if (ReadStatement(c + pos) < 1)
									{
										logDecompileError("Error parsing statement: " + string(c + pos, min(size - pos, size_t(80))));
										return;
									}
								}

								remapTarget(op1);
								applySwizzle(op1, op2);
								applySwizzle(op1, op4);
								sprintf_s(buffer, opcodeSize, "  %s = lerp(%s, %s, %s);\n", op1, op4, y, op2);
								appendOutput(buffer);

								while (c[pos] != 0x0a && pos < size) pos++; pos++;
								mLastStatement = nextIns;
								iNr += lookahead + 1;
								continue;
							}
						}

						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]), false, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2]), false, true);
						{
							const string w = swizCount(op1);
							const string expr = "max(" + mpF(op3, instr->asOperands[2], w) + ", " + mpF(op2, instr->asOperands[1], w) + ")";
							if (!instr->bSaturate)
								sprintf(buffer, "  %s = %s;\n", writeTarget(op1), expr.c_str());
							else
								sprintf(buffer, "  %s = saturate(%s);\n", writeTarget(op1), expr.c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					}
					case OPCODE_IMIN:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = "min(" + mpI(op3, instr->asOperands[2], true, w) + ", " + mpI(op2, instr->asOperands[1], true, w) + ")";
							if (!instr->bSaturate)
								sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
							else
								sprintf(buffer, "  %s = asfloatbits(saturate(%s));\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					case OPCODE_IMAX:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = "max(" + mpI(op3, instr->asOperands[2], true, w) + ", " + mpI(op2, instr->asOperands[1], true, w) + ")";
							if (!instr->bSaturate)
								sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
							else
								sprintf(buffer, "  %s = asfloatbits(saturate(%s));\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_MAD:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]), false, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2]), false, true);
						applySwizzle(op1, fixImm(op4, instr->asOperands[3]), false, true);
						{
							const string w = swizCount(op1);
							const string expr = preciseInstruction
								? ("mad(" + mpF(op2, instr->asOperands[1], w) + ", " + mpF(op3, instr->asOperands[2], w) + ", " + mpF(op4, instr->asOperands[3], w) + ")")
								: addExpr(mpF(op2, instr->asOperands[1], w) + " * " + mpF(op3, instr->asOperands[2], w), mpF(op4, instr->asOperands[3], w));
							if (!instr->bSaturate)
								sprintf(buffer, "  %s = %s;\n", writeTarget(op1), expr.c_str());
							else
								sprintf(buffer, "  %s = saturate(%s);\n", writeTarget(op1), expr.c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_IMAD:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						applySwizzle(op1, fixImm(op4, instr->asOperands[3], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = addExpr(mpI(op2, instr->asOperands[1], true, w) + " * " + mpI(op3, instr->asOperands[2], true, w), mpI(op4, instr->asOperands[3], true, w));
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					case OPCODE_UMAD:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true, true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true, true);
						applySwizzle(op1, fixImm(op4, instr->asOperands[3], true), true, true);
						{
							const string w = swizCount(op1);
							const string expr = addExpr(mpI(op2, instr->asOperands[1], false, w) + " * " + mpI(op3, instr->asOperands[2], false, w), mpI(op4, instr->asOperands[3], false, w));
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_DP2:
						remapTarget(op1);
						applySwizzle(".xy", fixImm(op2, instr->asOperands[1]));
						applySwizzle(".xy", fixImm(op3, instr->asOperands[2]));
						{
							const string expr = "dot(" + mpF(op2, instr->asOperands[1], "2") + ", " + mpF(op3, instr->asOperands[2], "2") + ")";
							if (!instr->bSaturate)
								sprintf(buffer, "  %s = %s;\n", writeTarget(op1), expr.c_str());
							else
								sprintf(buffer, "  %s = saturate(%s);\n", writeTarget(op1), expr.c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_DP3:
					{
						const int lookahead = 2;
						if (shader->dx9Shader && (iNr + lookahead < inst_count)) // FIXME: This is actually a lookahead code path and may not be DX9 specific
						{
							Instruction * nextIns[lookahead];
							for (int i = 0; i < lookahead; i++)
							{
								nextIns[i] = &(*instructions)[iNr + i + 1];
							}

							string outputOp1 = GetComponentStrFromInstruction(nextIns[1], 0);

							if (nextIns[0]->eOpcode == OPCODE_ADD && nextIns[1]->eOpcode == OPCODE_MAD &&
								IsInstructionOperandSame(instr, 0, nextIns[0], 1) == 1 && IsInstructionOperandSame(instr, 0, nextIns[0], 2) == 1 &&
								IsInstructionOperandSame(nextIns[0], 0, nextIns[1], 2) == 2 &&
								IsInstructionOperandSame(instr, 1, nextIns[1], 3, NULL, outputOp1.c_str()) == 1 && IsInstructionOperandSame(instr, 2, nextIns[1], 1, NULL, outputOp1.c_str()) == 1)
							{
								//read next instruction
								for (int i = 0; i < lookahead; i++)
								{
									while (c[pos] != 0x0a && pos < size) pos++; pos++;

									if (ReadStatement(c + pos) < 1)
									{
										logDecompileError("Error parsing statement: " + string(c + pos, min(size - pos, size_t(80))));
										return;
									}
								}

								remapTarget(op1);
								sprintf_s(op2, opcodeSize, "r%d.%s", nextIns[1]->asOperands[3].ui32RegisterNumber, GetComponentStrFromInstruction(nextIns[1], 3).c_str());
								sprintf_s(op3, opcodeSize, "r%d.%s", nextIns[1]->asOperands[1].ui32RegisterNumber, GetComponentStrFromInstruction(nextIns[1], 1).c_str());
								applySwizzle(op1, op2);
								applySwizzle(op1, op3);

								sprintf(buffer, "  %s = reflect(%s, %s);\n", writeTarget(op1), op2, op3);

								appendOutput(buffer);

								while (c[pos] != 0x0a && pos < size) pos++; pos++;
								mLastStatement = nextIns[1];
								iNr += lookahead + 1;
								continue;
							}
						}

						remapTarget(op1);
						applySwizzle(".xyz", fixImm(op2, instr->asOperands[1]));
						applySwizzle(".xyz", fixImm(op3, instr->asOperands[2]));
						{
							const string expr = "dot(" + mpF(op2, instr->asOperands[1], "3") + ", " + mpF(op3, instr->asOperands[2], "3") + ")";
							if (!instr->bSaturate)
								sprintf(buffer, "  %s = %s;\n", writeTarget(op1), expr.c_str());
							else
								sprintf(buffer, "  %s = saturate(%s);\n", writeTarget(op1), expr.c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					}

					case OPCODE_DP4:
					{
						const int lookahead = 1;
						if (shader->dx9Shader && (iNr + lookahead < inst_count)) // FIXME: This is actually a lookahead code path and may not be DX9 specific
						{
							remapTarget(op1);
							Instruction * nextInstr = &(*instructions)[iNr + 1];
							string outputOp0 = GetComponentStrFromInstruction(instr, 0);

							//nrm generate two instructions，dp4 and rsq
							if (nextInstr->eOpcode == OPCODE_RSQ && outputOp0.size() == 3)
							{
								applySwizzle(op1, op2);
								sprintf(buffer, "  %s = normalize(%s);\n", writeTarget(op1), ci(op2).c_str());
								appendOutput(buffer);

								//asm just one line，don't need call ReadStatement
								//have two instructions
								iNr++;

								// NOTE: NO CONTINUE HERE - NEED ONE BEFORE ELIMINATING DUPLICATE CODE BELOW
								// AND NEED A REGRESSION TEST BEFORE DOING THAT.
							}
							else
							{
								// XXX NOTE Duplicated code below!!!
								applySwizzle(".xyzw", fixImm(op2, instr->asOperands[1]));
								applySwizzle(".xyzw", fixImm(op3, instr->asOperands[2]));
								if (!instr->bSaturate)
									sprintf(buffer, "  %s = dot(%s, %s);\n", writeTarget(op1), ci(op2).c_str(), ci(op3).c_str());
								else
									sprintf(buffer, "  %s = saturate(dot(%s, %s));\n", writeTarget(op1), ci(op2).c_str(), ci(op3).c_str());
								appendOutput(buffer);
								// XXX NOTE Duplicated code below!!!
							}
						}
						else
						{
							// XXX NOTE Duplicated code above!!!
							remapTarget(op1);
							applySwizzle(".xyzw", fixImm(op2, instr->asOperands[1]));
							applySwizzle(".xyzw", fixImm(op3, instr->asOperands[2]));
							{
								const string expr = "dot(" + mpF(op2, instr->asOperands[1], "4") + ", " + mpF(op3, instr->asOperands[2], "4") + ")";
								if (!instr->bSaturate)
									sprintf(buffer, "  %s = %s;\n", writeTarget(op1), expr.c_str());
								else
									sprintf(buffer, "  %s = saturate(%s);\n", writeTarget(op1), expr.c_str());
							}
							appendOutput(buffer);
							removeBoolean(op1);
							// XXX NOTE Duplicated code above!!!
						}
						break;
					}
					case OPCODE_DP2ADD:
						remapTarget(op1);
						applySwizzle(".xy", op2);
						applySwizzle(".xy", op3);
						applySwizzle(".xy", op4);
						sprintf(buffer, "  %s = dot2(%s, %s) + %s;\n", writeTarget(op1), ci(op2).c_str(), ci(op3).c_str(), ci(op4).c_str());
						appendOutput(buffer);

						//dx9
						break;

						//dx9
					case OPCODE_LRP:
						remapTarget(op1);
						applySwizzle(op1, op2);
						applySwizzle(op1, op3);
						applySwizzle(op1, op4);
						sprintf(buffer, "  %s = lerp(%s, %s, %s);\n", writeTarget(op1), ci(op4).c_str(), ci(op3).c_str(), ci(op2).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_POW:
						remapTarget(op1);
						applySwizzle(op1, op2);
						applySwizzle(op1, op3);
						sprintf(buffer, "  %s = pow(%s, %s);\n", writeTarget(op1), ci(op2).c_str(), ci(op3).c_str());
						appendOutput(buffer);
						break;
						//dx9
					case OPCODE_RSQ:
					{
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						if (!instr->bSaturate) {
							// The DX9 port switched this to 1/sqrt(), however
							// it is unclear why that was necessary - rsqrt
							// should work in everything since vs_1_1 and
							// ps_2_0 (and in fact the regular sqrt didn't
							// exist until shader model 4). Look up "fast
							// inverse square root" to have your mind blown and
							// get an idea of why this matters.
							//
							// Reverting this to rsqrt since the DX9 decompiler
							// support is clearly unfinished and no explanation
							// for this change was provided.
							//
							sprintf(buffer, "  %s = rsqrt(%s);\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						} else {
							sprintf(buffer, "  %s = saturate(rsqrt(%s));\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					}

					// Double checked this while looking at other round bugs.  Looks correct to use 'floor'.
					case OPCODE_ROUND_NI:
					{
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						if (!instr->bSaturate)
							sprintf(buffer, "  %s = floor(%s);\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						else
							sprintf(buffer, "  %s = saturate(floor(%s));\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					}
					case OPCODE_ROUND_PI:
					{
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						if (!instr->bSaturate)
							sprintf(buffer, "  %s = ceil(%s);\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						else
							sprintf(buffer, "  %s = saturate(ceil(%s));\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					}

					// Was previously doing a Round operation, but that is not correct because this needs to
					// round toward zero, and Round can go larger.  Trunc(1.6)->1.0 Round(1.6)->2.0
					// Also removed the unrolling, the instruction works with swizzle. e.g. r0.xy = trunc(r2.yz)
					case OPCODE_ROUND_Z:
					{
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						if (!instr->bSaturate)
							sprintf(buffer, "  %s = trunc(%s);\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						else
							sprintf(buffer, "  %s = saturate(trunc(%s));\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					}

					// Round_NE is Round Nearest Even, and using HLSL Round here is correct.
					// But it previously used a *0.5*2 rounding which is unnecessary.
					// The HLSL intrinsics of Round will already do that.
					case OPCODE_ROUND_NE:
					{
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						if (!instr->bSaturate)
							sprintf(buffer, "  %s = round(%s);\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						else
							sprintf(buffer, "  %s = saturate(round(%s));\n", writeTarget(op1), mpF(op2, instr->asOperands[1], swizCount(op1)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					}
					case OPCODE_FTOI:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						{
							const string w = swizCount(op1);
							const string expr = "(" + string(mpInt ? (mpSigned ? "min16int" : "min16uint") : "int") + w + ")" + ci(op2);
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_FTOU:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						{
							const string w = swizCount(op1);
							const string expr = "(" + string(mpInt ? (mpSigned ? "min16int" : "min16uint") : "uint") + w + ")" + ci(op2);
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), mpIntOut(expr, w).c_str());
						}
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_SINCOS:
						remapTarget(op1);
						remapTarget(op2);
						if (!strcmp(op1, "null") || !strcmp(op2, "null"))
						{
							const bool cosine = !strcmp(op1, "null");
							char *dst = cosine ? op2 : op1;
							applySwizzle(dst, fixImm(op3, instr->asOperands[2]));
							sprintf(buffer, "  %s = %s(%s);\n", writeTarget(dst), cosine ? "cos" : "sin", ci(op3).c_str());
							appendOutput(buffer);
						}
						else
						{
							strcpy_s(op13, op3);
							applySwizzle(op1, fixImm(op3, instr->asOperands[2]));
							applySwizzle(op2, fixImm(op13, instr->asOperands[2]));
							if (!hasWordTemps && mIntegerIndexableTemps.empty() && mIntegerOutputs.empty() && !strcmp(op3, op13) && swizCount(op1) == swizCount(op2))
							{
								sprintf(buffer, "  sincos(%s, %s, %s);\n", ci(op3).c_str(), writeTarget(op1), writeTarget(op2));
								appendOutput(buffer);
							}
							else
							{
								appendOutput("  {\n");
								sprintf(buffer, "  float%s _sin = sin(%s);\n", swizCount(op1).c_str(), ci(op3).c_str());
								appendOutput(buffer);
								sprintf(buffer, "  %s = cos(%s);\n", writeTarget(op2), ci(op13).c_str());
								appendOutput(buffer);
								sprintf(buffer, "  %s = _sin;\n", writeTarget(op1));
								appendOutput(buffer);
								appendOutput("  }\n");
							}
						}
						removeBoolean(op1);
						removeBoolean(op2);
						break;

						// Failing case of: "movc_sat r2.xyzw, r2.xxxx, r7.xyzw, r4.xyzw"
						// Turned into: 
						// r2.x = saturate(r2.x ? r7.x : r4.x);
						// r2.y = saturate(r2.x ? r7.y : r4.y);
						// r2.z = saturate(r2.x ? r7.z : r4.z);
						// r2.w = saturate(r2.x ? r7.w : r4.w);
						// which damages r2.x at the first line, and uses it in each. 
						// Changed it to just be:   "r2.xyzw = saturate(r2.xxxx ? r7.xyzw : r4.xyzw);"
						// But I'm not sure why this was unrolled to begin with.
					case OPCODE_MOVC:
					{
						remapTarget(op1);
						string condExpr;
						if (mPendingCmpInst == iNr && !mPendingCmp.empty())
						{
							condExpr = "(" + mPendingCmp + ")";
							mPendingCmp.clear();
							mPendingCmpInst = SIZE_MAX;
						}
						else
						{
							applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
							convertToUInt(op2);
							condExpr = ci(op2);
						}
						// Only preserve raw bits when a selected operand may hold an integer, subnormal, or sign mask.
						const bool integer = !instr->bSaturate && (mpInt || (currentInstIndex < movcNeedsBits.size() ? movcNeedsBits[currentInstIndex] : true));
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], integer), integer, true);
						applySwizzle(op1, fixImm(op4, instr->asOperands[3], integer), integer, true);
						const string w = swizCount(op1);
						if (integer)
						{
							auto bits = [&](char *value, const Operand &operand) {
								// movc source modifiers operate on the float before the bitcast.
								string raw = operand.eType == OPERAND_TYPE_IMMEDIATE32 ? ci(convertToUInt(value)) : "asuint(" + ci(value) + ")";
								return mpInt ? wrapMinPrec(raw, operand, dstPrec, w) : raw;
							};
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1),
								mpIntOut(condExpr + " ? " + bits(op3, instr->asOperands[2]) + " : " + bits(op4, instr->asOperands[3]), w).c_str());
						}
						else if (!instr->bSaturate)
							sprintf(buffer, "  %s = %s ? %s : %s;\n", writeTarget(op1), condExpr.c_str(),
								mpF(op3, instr->asOperands[2], w).c_str(), mpF(op4, instr->asOperands[3], w).c_str());
						else
							sprintf(buffer, "  %s = saturate(%s ? %s : %s);\n", writeTarget(op1), condExpr.c_str(),
								mpF(op3, instr->asOperands[2], w).c_str(), mpF(op4, instr->asOperands[3], w).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					}

					// Big change to all these boolean test opcodes.  All were unrolled and generated a code line per component.
					// To make the boolean tests work correctly for AND, these were rolled back into one, and added to the boolean
					// set list as a complete operand, like 'r0.xyw'.
					case OPCODE_NE:
					case OPCODE_INE:
					case OPCODE_EQ:
					case OPCODE_IEQ:
					case OPCODE_LT:
					case OPCODE_ILT:
					case OPCODE_ULT:
					case OPCODE_GE:
					case OPCODE_IGE:
					case OPCODE_UGE:
					{
						remapTarget(op1);
						const bool isInt = instr->eOpcode == OPCODE_INE || instr->eOpcode == OPCODE_IEQ ||
							instr->eOpcode == OPCODE_ILT || instr->eOpcode == OPCODE_IGE;
						const bool isUint = instr->eOpcode == OPCODE_ULT || instr->eOpcode == OPCODE_UGE;
						const char *sym = (instr->eOpcode == OPCODE_NE || instr->eOpcode == OPCODE_INE) ? "!=" :
							(instr->eOpcode == OPCODE_EQ || instr->eOpcode == OPCODE_IEQ) ? "==" :
							(instr->eOpcode == OPCODE_LT || instr->eOpcode == OPCODE_ILT || instr->eOpcode == OPCODE_ULT) ? "<" : ">=";
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], isInt || isUint), isInt || isUint, !isInt && !isUint);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], isInt || isUint), isInt || isUint, !isInt && !isUint);
						string lhs = isInt ? ci(convertToInt(op2)) : isUint ? ci(convertToUInt(op2)) : ci(op2);
						string rhs = isInt ? ci(convertToInt(op3)) : isUint ? ci(convertToUInt(op3)) : ci(op3);
						const OPERAND_MIN_PRECISION p1 = instr->asOperands[1].eMinPrecision;
						const OPERAND_MIN_PRECISION p2 = instr->asOperands[2].eMinPrecision;
						const OPERAND_MIN_PRECISION sharedP = p1 != OPERAND_MIN_PRECISION_DEFAULT ? p1 : p2;
						if (sharedP != OPERAND_MIN_PRECISION_DEFAULT)
						{
							const string w = swizCount(op1);
							if (p1 != OPERAND_MIN_PRECISION_DEFAULT) lhs = wrapMinPrec(lhs, instr->asOperands[1], p1, w);
							else if (instr->asOperands[1].eType == OPERAND_TYPE_IMMEDIATE32) lhs = wrapMinPrec(lhs, instr->asOperands[1], sharedP, w);
							if (p2 != OPERAND_MIN_PRECISION_DEFAULT) rhs = wrapMinPrec(rhs, instr->asOperands[2], p2, w);
							else if (instr->asOperands[2].eType == OPERAND_TYPE_IMMEDIATE32) rhs = wrapMinPrec(rhs, instr->asOperands[2], sharedP, w);
						}
						const string cmpExpr = lhs + " " + sym + " " + rhs;
						if (!preciseInstruction && iNr < fusedCmpNext.size() && fusedCmpNext[iNr])
						{
							mPendingCmp = cmpExpr;
							mPendingCmpInst = iNr + 1;
							removeBoolean(op1);
							break;
						}
						sprintf(buffer, "  %s = asfloat(cmp(%s) ? ~0u : 0u);\n", writeTarget(op1), cmpExpr.c_str());
						appendOutput(buffer);
						addBoolean(op1);
						break;
					}

					// Switch statement in HLSL was missing. Added because AC4 uses it.
					case OPCODE_SWITCH:
						applySwizzle(".x", op1, true);
						sprintf(buffer, "  switch (%s) {\n", ci(convertToInt(op1)).c_str());
						appendOutput(buffer);
						break;
					case OPCODE_CASE:
						applySwizzle(".x", fixImm(op1, instr->asOperands[0], true), true);
						sprintf(buffer, "  case %s:\n", op1);
						appendOutput(buffer);
						break;
					case OPCODE_ENDSWITCH:
						sprintf(buffer, "  }\n");
						appendOutput(buffer);
						break;
					case OPCODE_DEFAULT:
						sprintf(buffer, "  default :\n");
						appendOutput(buffer);
						break;

					case OPCODE_IF:
					{
						string test;
						if (mPendingCmpInst == iNr && !mPendingCmp.empty())
						{
							test = instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ("!(" + mPendingCmp + ")") : mPendingCmp;
							mPendingCmp.clear();
							mPendingCmpInst = SIZE_MAX;
						}
						else
						{
							applySwizzle(".x", op1);
							test = "asuint(" + ci(op1) + (instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ") == 0" : ") != 0");
						}
						if (readUAV) splitStore = GradientBranchSplit(*instructions, iNr);
						if (splitStore)
						{
							string name = "_write" + to_string(splitStore);
							appendOutput(("  bool " + name + " = " + test + ";\n").c_str());
							appendOutput(("  [flatten] if (" + name + ") {\n").c_str());
						}
						else if (shader->eShaderType == PIXEL_SHADER && BranchWritesOutput(*instructions, iNr))
							appendOutput(("  [branch] if (" + test + ") {\n").c_str());
						else
							appendOutput(("  if (" + test + ") {\n").c_str());
						break;
					}
					case OPCODE_ELSE:
						sprintf(buffer, "  } else {\n");
						appendOutput(buffer);
						break;
					case OPCODE_ENDIF:
						sprintf(buffer, "  }\n");
						appendOutput(buffer);
						break;

					case OPCODE_LOOP:
						// Preserve DXBC loops. Otherwise FXC can try to unroll a loop containing implicit texture gradients.
						sprintf(buffer, "  %swhile (true) {\n", shader->dx9Shader ? "" : "[loop] ");
						appendOutput(buffer);
						break;
					case OPCODE_BREAK:
						sprintf(buffer, "  break;\n");
						appendOutput(buffer);
						break;
					case OPCODE_BREAKC:
					{
						string test;
						if (mPendingCmpInst == iNr && !mPendingCmp.empty())
						{
							test = instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ("!(" + mPendingCmp + ")") : mPendingCmp;
							mPendingCmp.clear();
							mPendingCmpInst = SIZE_MAX;
						}
						else
						{
							applySwizzle(".x", op1);
							test = "asuint(" + ci(op1) + (instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ") == 0" : ") != 0");
						}
						sprintf(buffer, "  if (%s) break;\n", test.c_str());
						appendOutput(buffer);
						break;
					}
					case OPCODE_CONTINUE:
						sprintf(buffer, "  continue;\n");
						appendOutput(buffer);
						break;
					case OPCODE_CONTINUEC:
					{
						string test;
						if (mPendingCmpInst == iNr && !mPendingCmp.empty())
						{
							test = instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ("!(" + mPendingCmp + ")") : mPendingCmp;
							mPendingCmp.clear();
							mPendingCmpInst = SIZE_MAX;
						}
						else
						{
							applySwizzle(".x", op1);
							test = "asuint(" + ci(op1) + (instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ") == 0" : ") != 0");
						}
						sprintf(buffer, "  if (%s) continue;\n", test.c_str());
						appendOutput(buffer);
						break;
					}
					case OPCODE_ENDLOOP:
						sprintf(buffer, "  }\n");
						appendOutput(buffer);
						break;
					
						// Found in Witcher3 Compute Shaders 
					case OPCODE_SYNC:
					{
						const bool shared = (instr->ui32SyncFlags & SYNC_THREAD_GROUP_SHARED_MEMORY) != 0;
						const bool device = (instr->ui32SyncFlags & (SYNC_UNORDERED_ACCESS_VIEW_MEMORY_GROUP | SYNC_UNORDERED_ACCESS_VIEW_MEMORY_GLOBAL)) != 0;
						const char *scope = device ? (shared ? "All" : "Device") : "Group";
						const char *sync = (instr->ui32SyncFlags & SYNC_THREADS_IN_GROUP) ? "WithGroupSync" : "";
						sprintf(buffer, "  %sMemoryBarrier%s();\n", scope, sync);
						appendOutput(buffer);
						break;
					}

					case OPCODE_SWAPC:
					{
						remapTarget(op1);
						remapTarget(op2);
						removeBoolean(op1);		// The code damages the op1, op2 below.
						removeBoolean(op2);
						// FIXME: May need fixup for read from constant buffer of unidentified type
						// Compute both results before committing either one, even for overlapping registers.
						bool integer = currentInstIndex < movcNeedsBits.size() ? movcNeedsBits[currentInstIndex] : true;
						if (!integer)
						{
							for (uint32_t d = 0; d < 2; ++d)
							{
								const Operand &dst = instr->asOperands[d];
								if (dst.eType == OPERAND_TYPE_TEMP && (wordLaneMask(dst.ui32RegisterNumber) & destLaneMask(dst)))
									integer = true;
							}
						}
						strcpy_s(op13, op3);
						strcpy_s(op14, op4);
						strcpy_s(op15, op5);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true);
						applySwizzle(op1, fixImm(op4, instr->asOperands[3], integer), integer, true);
						applySwizzle(op1, fixImm(op5, instr->asOperands[4], integer), integer, true);
						applySwizzle(op2, fixImm(op13, instr->asOperands[2], true), true);
						applySwizzle(op2, fixImm(op14, instr->asOperands[3], integer), integer, true);
						applySwizzle(op2, fixImm(op15, instr->asOperands[4], integer), integer, true);
						auto bits = [&](char *value, const Operand &operand) {
							return operand.eType == OPERAND_TYPE_IMMEDIATE32 ? ci(convertToUInt(value)) : "asuint(" + ci(value) + ")";
						};
						string type = (integer ? "uint" : "float") + swizCount(op1);
						appendOutput("  {\n");
						if (integer)
						{
							sprintf(buffer, "  %s _swap = asuint(%s) ? %s : %s;\n", type.c_str(), ci(op3).c_str(),
								bits(op5, instr->asOperands[4]).c_str(), bits(op4, instr->asOperands[3]).c_str());
							appendOutput(buffer);
							sprintf(buffer, "  %s = asfloatbits(asuint(%s) ? %s : %s);\n", writeTarget(op2), ci(op13).c_str(),
								bits(op14, instr->asOperands[3]).c_str(), bits(op15, instr->asOperands[4]).c_str());
							appendOutput(buffer);
							sprintf(buffer, "  %s = asfloatbits(_swap);\n", writeTarget(op1));
						}
						else
						{
							sprintf(buffer, "  %s _swap = asuint(%s) ? %s : %s;\n", type.c_str(), ci(op3).c_str(), ci(op5).c_str(), ci(op4).c_str());
							appendOutput(buffer);
							sprintf(buffer, "  %s = asuint(%s) ? %s : %s;\n", writeTarget(op2), ci(op13).c_str(), ci(op14).c_str(), ci(op15).c_str());
							appendOutput(buffer);
							sprintf(buffer, "  %s = _swap;\n", writeTarget(op1));
						}
						appendOutput(buffer);
						appendOutput("  }\n");
						break;
					}

					// This generated code needed to change because the fxc compiler generates bad code when
					// using the sample that they specify in the documentation at:
					// http://msdn.microsoft.com/en-us/library/windows/desktop/hh446837(v=vs.85).aspx
					// I worked out the alternate technique that works for all, and does not tickle
					// the bug that treats 0x80000000 as "-0" as a uint, where it should not exist.
					case OPCODE_BFI:
					{
						remapTarget(op1);
						removeBoolean(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						applySwizzle(op1, fixImm(op3, instr->asOperands[2], true), true);
						applySwizzle(op1, fixImm(op4, instr->asOperands[3], true), true);
						applySwizzle(op1, fixImm(op5, instr->asOperands[4], true), true);
						// Fails: bitmask.%c = (((1 << %s) - 1) << %s) & 0xffffffff;
						// FIXME: May need fixup for read from constant buffer of unidentified type
						string type = "uint" + swizCount(op1);
						appendOutput("  {\n");
						sprintf(buffer, "  %s _offset = %s & 31u, _mask = ((1u << (%s & 31u)) - 1u) << _offset;\n",
							type.c_str(), ci(convertToUInt(op3)).c_str(), ci(convertToUInt(op2)).c_str());
						appendOutput(buffer);
						sprintf(buffer, "  %s = asfloatbits(((%s << _offset) & _mask) | (%s & ~_mask));\n", writeTarget(op1), ci(convertToUInt(op4)).c_str(), ci(convertToUInt(op5)).c_str());
						appendOutput(buffer);
						appendOutput("  }\n");
						break;
					}

					// Was missing the sample_aoffimmi variant. Added as matching sample_b type. Used in FC4.
					case OPCODE_SAMPLE:
					// Missing opcode for WatchDogs.  Very similar to SAMPLE_L, so copied from there.
					case OPCODE_SAMPLE_B:
					case OPCODE_SAMPLE_L:
					case OPCODE_SAMPLE_D:
					case OPCODE_SAMPLE_C:
					//   sample_c_lz_indexable(texture2d)(float,float,float,float) r1.y, r3.zwzz, t0.xxxx, s1, r1.z
					case OPCODE_SAMPLE_C_LZ:
					{
						if (shader->dx9Shader)
						{
							remapTarget(op1);
							applySwizzle(".xyzw", op2);

							int textureId = atoi(&op3[1]);
							sprintf(buffer, "  %s = %s.Sample(%s);\n", writeTarget(op1),
								mTextureNames[textureId].c_str(), ci(op2).c_str());

							appendOutput(buffer);
							break;
						}
						//	else if (!strncmp(statement, "sample_indexable", strlen("sample_indexable")))
						remapTarget(op1);
						int texture = instr->asOperands[2].ui32RegisterNumber;
						int sampler = instr->asOperands[3].ui32RegisterNumber;
						const string &type = mTextureType[texture];
						bool compare = instr->eOpcode == OPCODE_SAMPLE_C || instr->eOpcode == OPCODE_SAMPLE_C_LZ;
						string args = (compare ? mSamplerComparisonNames : mSamplerNames)[sampler];
						args += ", " + textureOperand(op2, instr->asOperands[1], textureMask(type));
						string method = "Sample";
						currentInstIndex = iNr;
				switch (instr->eOpcode)
						{
							case OPCODE_SAMPLE_L: method = "SampleLevel"; break;
							case OPCODE_SAMPLE_B: method = "SampleBias"; break;
							case OPCODE_SAMPLE_D: method = "SampleGrad"; break;
							case OPCODE_SAMPLE_C: method = "SampleCmp"; break;
							case OPCODE_SAMPLE_C_LZ: method = "SampleCmpLevelZero"; break;
						}
						if (instr->eOpcode == OPCODE_SAMPLE_D)
						{
							string mask = textureMask(type, false, true);
							args += ", " + textureOperand(op5, instr->asOperands[4], mask);
							args += ", " + textureOperand(op6, instr->asOperands[5], mask);
						}
						else if (instr->eOpcode != OPCODE_SAMPLE)
							args += ", " + textureOperand(op5, instr->asOperands[4], ".x");
						args += textureOffset(*instr, type);
						writeTextureResult(*instr, mTextureNames[texture] + "." + method + "(" + args + ")" + resourceSwizzle(op3));
						break;
					}

					// This opcode was missing, and used in WatchDogs. 
					// expected code "samplepos r0.xy, t1.xyxx, v1.x" -> "r0.xy = t1.GetSamplePosition(v1.x);"
					case OPCODE_SAMPLE_POS:
					{
						remapTarget(op1);
						string method = !strncmp(op2, "rasterizer", 10) ? "GetRenderTargetSamplePosition"
							: mTextureNames[instr->asOperands[1].ui32RegisterNumber] + ".GetSamplePosition";
						string index = textureOperand(op3, instr->asOperands[2], ".x", true);
						writeTextureResult(*instr, method + "(" + index + ")" + resourceSwizzle(op2));
						break;
					}

						// Missing opcode, used in FC4.  Similar to 'sample'
						// lod dest[.mask], srcAddress[.swizzle], srcResource[.swizzle], srcSampler
						// ret Object.CalculateLevelOfDetail(sampler_state S, float x);
						// "lod r0.x, r0.xyzx, t2.y, s2" -> "r0.x = t2.CalculateLevelOfDetailUnclamped(s2, r0.xyz);"
						// CalculateLevelOfDetailUnclamped compiles to t2.y, 
						// CalculateLevelOfDetail compiles to t2.x
					case OPCODE_LOD:
					{
						remapTarget(op1);
						int texture = instr->asOperands[2].ui32RegisterNumber;
						int sampler = instr->asOperands[3].ui32RegisterNumber;
						string coords = textureOperand(op2, instr->asOperands[1], textureMask(mTextureType[texture], false, true));
						string mask = resourceSwizzle(op3);
						string method = mask == ".x" ? "CalculateLevelOfDetail" : "CalculateLevelOfDetailUnclamped";
						string args = "(" + mSamplerNames[sampler] + ", " + coords + ")";
						string expression = mTextureNames[texture] + "." + method + args;
						if (mask.size() > 2)
							expression = "float4(" + mTextureNames[texture] + ".CalculateLevelOfDetail" + args + ", " + expression + ", 0.0, 0.0)" + mask;
						writeTextureResult(*instr, expression);
						break;
					}

					case OPCODE_GATHER4:
					case OPCODE_GATHER4_C:
					// Add the Gather4_PO opcodes for Dragon Age.  Copied from Gather4.
					//   gather4_po dest[.mask], srcAddress[.swizzle], srcOffset[.swizzle], srcResource[.swizzle], srcSampler[.select_component]
					//   output.color	= texture2d.Gather(samplerState, input.texcoord, int2(0,0));
					case OPCODE_GATHER4_PO:
					// gather4_po_c dest[.mask], srcAddress[.swizzle], srcOffset[.swizzle], srcResource[.swizzle], srcSampler[.R], srcReferenceValue
					case OPCODE_GATHER4_PO_C:
					{
						remapTarget(op1);
						bool offset = instr->eOpcode == OPCODE_GATHER4_PO || instr->eOpcode == OPCODE_GATHER4_PO_C;
						bool compare = instr->eOpcode == OPCODE_GATHER4_C || instr->eOpcode == OPCODE_GATHER4_PO_C;
						int texture = instr->asOperands[offset ? 3 : 2].ui32RegisterNumber;
						int sampler = instr->asOperands[offset ? 4 : 3].ui32RegisterNumber;
						const string &type = mTextureType[texture];
						string method = compare ? "GatherCmp" : "Gather";
						const char *channel = strrchr(offset ? op5 : op4, '.');
						if (channel && channel[1] == 'y') method += "Green";
						if (channel && channel[1] == 'z') method += "Blue";
						if (channel && channel[1] == 'w') method += "Alpha";
						string args = (compare ? mSamplerComparisonNames : mSamplerNames)[sampler];
						args += ", " + textureOperand(op2, instr->asOperands[1], textureMask(type));
						if (compare)
							args += ", " + textureOperand(offset ? op6 : op5, instr->asOperands[offset ? 5 : 4], ".x");
						if (offset)
							args += ", " + textureOperand(op3, instr->asOperands[2], ".xy", true);
						else
							args += textureOffset(*instr, type);
						string expression = mTextureNames[texture] + "." + method + "(" + args + ")" + resourceSwizzle(offset ? op4 : op3);
						writeTextureResult(*instr, expression, integerTexture(type));
						break;
					}

						// For the _aoffimmi format, this was picking up 0..15, instead of the necessary -8..7
						// It's a 4 bit number being used in an int, hence missing negatives.
						// This fix follows the form of the _Gather opcode above, but should maybe use the
						// instr-> parameters after they are fixed.
						// Fixed both _LD and LD_MS
					case OPCODE_LD:
					case OPCODE_LD_MS:
					{
						remapTarget(op1);
						int texture = instr->asOperands[2].ui32RegisterNumber;
						const string &type = mTextureType[texture];
						string args = textureOperand(op2, instr->asOperands[1], textureMask(type, true), true);
						if (instr->eOpcode == OPCODE_LD_MS)
							args += ", " + textureOperand(op4, instr->asOperands[3], ".x", true);
						args += textureOffset(*instr, type);
						writeTextureResult(*instr, mTextureNames[texture] + ".Load(" + args + ")" + resourceSwizzle(op3), integerTexture(type));
						break;
					}

					case OPCODE_LD_STRUCTURED:
					{
						parse_ld_structured(shader, c, pos, size, instr);
						break;
					}
						//	  gInstanceBuffer[worldMatrixOffset] = x.y;
					case OPCODE_STORE_STRUCTURED:
					{
						parse_store_structured(shader, c, pos, size, instr);
						break;
					}

						// Missing opcodes for SM5.  Not implemented yet, but we want to generate some sort of code, in case
						// these are used in needed shaders.  That way we can hand edit the shader to make it usable, until 
						// this is completed.
					case OPCODE_STORE_UAV_TYPED:
					case OPCODE_LD_UAV_TYPED:
					{
						remapTarget(op1);
						bool store = instr->eOpcode == OPCODE_STORE_UAV_TYPED;
						int slot = instr->asOperands[store ? 0 : 2].ui32RegisterNumber;
						const string &type = mUAVType[slot];
						string address = textureOperand(op2, instr->asOperands[1], textureMask(type), true, true);
						string element = mUAVNames[slot] + "[" + address + "]";
						if (store)
						{
							string mask = componentMask(textureElementWidth(type));
							string value = textureOperand(op3, instr->asOperands[2], mask, integerTexture(type));
							if (type.find("<uint") != string::npos)
								value = "asuint(" + value + ")";
							appendOutput(("  " + element + " = " + value + ";\n").c_str());
						}
						else
							writeTextureResult(*instr, element + resourceSwizzle(op3), integerTexture(type));
						break;
					}
					case OPCODE_LD_RAW:
					case OPCODE_STORE_RAW:
					{
						remapTarget(op1);
						bool store = instr->eOpcode == OPCODE_STORE_RAW;
						char *reg = store ? op1 : op3;
						int slot = instr->asOperands[store ? 0 : 2].ui32RegisterNumber;
						string name = reg[0] == 'g' ? "g" + to_string(slot) : (reg[0] == 'u' ? mUAVNames : mTextureNames)[slot];
						string address = textureOperand(op2, instr->asOperands[1], ".x", true, true);
						const char *storeMask = strrchr(op1, '.');
						string mask = store ? (storeMask ? storeMask : ".x") : resourceSwizzle(op3);
						int width = mask.find('w') != string::npos ? 4 : mask.find('z') != string::npos ? 3 : mask.find('y') != string::npos ? 2 : 1;
						string suffix = width > 1 ? to_string(width) : "";
						if (reg[0] == 'g')
						{
							if (mPerFieldWordTGSM.count(slot) && instr->asOperands[1].eType == OPERAND_TYPE_IMMEDIATE32)
							{
								uint32_t byteOff = 0;
								memcpy(&byteOff, &instr->asOperands[1].afImmediates[0], sizeof(byteOff));
								const uint32_t baseWord = byteOff / 4u;
								const auto &sOffs = mSignedAtomicTGSMWordOffsets[slot];
								if (store)
								{
									string value = textureOperand(op3, instr->asOperands[2], mask, true);
									for (int i = 0; i < width; ++i)
									{
										const uint32_t w = baseWord + static_cast<uint32_t>(i);
										const char *castFn = sOffs.count(w) ? "asint(" : "asuint(";
										appendOutput(("  " + name + ".f" + to_string(w) + " = " + castFn + value + ")." + mask[i + 1] + ";\n").c_str());
									}
								}
								else
								{
									string expr;
									for (int i = 0; i < width; ++i)
									{
										if (i) expr += ", ";
										const uint32_t w = baseWord + static_cast<uint32_t>(i);
										const string field = name + ".f" + to_string(w);
										expr += sOffs.count(w) ? ("asuint(" + field + ")") : field;
									}
									if (width > 1) expr = "uint" + suffix + "(" + expr + ")";
									writeTextureResult(*instr, expr, true);
								}
							}
							else
							{
								string index = name + "[((" + address + ") >> 2)";
								if (store)
								{
									string value = textureOperand(op3, instr->asOperands[2], mask, true);
									const char *castFn = mSignedAtomicTGSM.count(slot) ? "asint(" : "asuint(";
									for (int i = 0; i < width; ++i)
										appendOutput(("  " + index + " + " + to_string(i) + "] = " + castFn + value + ")." + mask[i + 1] + ";\n").c_str());
								}
								else
								{
									string value = index + "]";
									for (int i = 1; i < width; ++i)
										value += ", " + index + " + " + to_string(i) + "]";
									writeTextureResult(*instr, "uint" + suffix + "(" + value + ")" + mask, true);
								}
							}
						}
						else if (store)
						{
							string value = textureOperand(op3, instr->asOperands[2], mask, true);
							appendOutput(("  " + name + ".Store" + suffix + "(" + address + ", asuint(" + value + "));\n").c_str());
						}
						else
							writeTextureResult(*instr, name + ".Load" + suffix + "(" + address + ")" + mask, true);
						break;
					}

					case OPCODE_MSAD:
					{
						remapTarget(op1);
						removeBoolean(op1);
						const uint32_t mask = instr->asOperands[0].eSelMode == OPERAND_4_COMPONENT_MASK_MODE
							? instr->asOperands[0].ui32CompMask : 0xFu;
						static const char *laneMasks[4] = { ".x", ".y", ".z", ".w" };
						string expr;
						int count = 0;
						for (int b = 0; b < 4; ++b)
						{
							if (!(mask & (1u << b))) continue;
							strcpy_s(op12, op2);
							strcpy_s(op13, op3);
							strcpy_s(op14, op4);
							applySwizzle(laneMasks[b], fixImm(op12, instr->asOperands[1], true), true);
							applySwizzle(laneMasks[b], fixImm(op13, instr->asOperands[2], true), true);
							applySwizzle(laneMasks[b], fixImm(op14, instr->asOperands[3], true), true);
							if (count++) expr += ", ";
							expr += "msad4(" + ci(convertToUInt(op12)) + ", uint2(" + ci(convertToUInt(op13)) + ", 0u), uint4(" + ci(convertToUInt(op14)) + ", 0u, 0u, 0u)).x";
						}
						if (count > 1) expr = "uint" + to_string(count) + "(" + expr + ")";
						sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), expr.c_str());
						appendOutput(buffer);
						break;
					}

					case OPCODE_CHECK_ACCESS_FULLY_MAPPED:
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1], true), true);
						sprintf(buffer, "  %s = asfloat(CheckAccessFullyMapped(%s) ? ~0u : 0u);\n", writeTarget(op1), ci(convertToUInt(op2)).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_DMOV:
					case OPCODE_DADD:
					case OPCODE_DMUL:
					case OPCODE_DDIV:
					case OPCODE_DFMA:
					case OPCODE_DRCP:
					case OPCODE_DMAX:
					case OPCODE_DMIN:
					{
						remapTarget(op1);
						removeBoolean(op1);
						const int pairs = doublePairCount(instr->asOperands[0]);
						vector<string> exprs;
						for (int p = 0; p < pairs; ++p)
						{
							const int slot = doubleDstPairSlot(instr->asOperands[0], p);
							string a = readDoublePair(instr->asOperands[1], op2, slot);
							string expr;
							switch (instr->eOpcode)
							{
								case OPCODE_DMOV: expr = a; break;
								case OPCODE_DRCP: expr = "rcp(" + a + ")"; break;
								case OPCODE_DADD: expr = a + " + " + readDoublePair(instr->asOperands[2], op3, slot); break;
								case OPCODE_DMUL: expr = a + " * " + readDoublePair(instr->asOperands[2], op3, slot); break;
								case OPCODE_DDIV: expr = a + " / " + readDoublePair(instr->asOperands[2], op3, slot); break;
								case OPCODE_DMAX: expr = "max(" + a + ", " + readDoublePair(instr->asOperands[2], op3, slot) + ")"; break;
								case OPCODE_DMIN: expr = "min(" + a + ", " + readDoublePair(instr->asOperands[2], op3, slot) + ")"; break;
								case OPCODE_DFMA: expr = "fma(" + a + ", " + readDoublePair(instr->asOperands[2], op3, slot) + ", " + readDoublePair(instr->asOperands[3], op4, slot) + ")"; break;
							}
							exprs.push_back(expr);
						}
						writeDoublePairs(op1, instr->asOperands[0], exprs);
						break;
					}

					case OPCODE_DMOVC:
					{
						remapTarget(op1);
						removeBoolean(op1);
						const int pairs = doublePairCount(instr->asOperands[0]);
						static const char *condMasks[2] = { ".x", ".y" };
						vector<string> exprs;
						for (int p = 0; p < pairs; ++p)
						{
							const int slot = doubleDstPairSlot(instr->asOperands[0], p);
							strcpy_s(op12, op2);
							applySwizzle(condMasks[slot], fixImm(op12, instr->asOperands[1], true), true);
							string a = readDoublePair(instr->asOperands[2], op3, slot);
							string b = readDoublePair(instr->asOperands[3], op4, slot);
							exprs.push_back("(asuint(" + ci(op12) + ") ? " + a + " : " + b + ")");
						}
						writeDoublePairs(op1, instr->asOperands[0], exprs);
						break;
					}

					case OPCODE_DEQ:
					case OPCODE_DGE:
					case OPCODE_DLT:
					case OPCODE_DNE:
					{
						remapTarget(op1);
						removeBoolean(op1);
						const char *cmpOp = instr->eOpcode == OPCODE_DEQ ? "==" : instr->eOpcode == OPCODE_DGE ? ">=" : instr->eOpcode == OPCODE_DLT ? "<" : "!=";
						const int pairs = (instr->asOperands[0].eSelMode == OPERAND_4_COMPONENT_MASK_MODE &&
							((instr->asOperands[0].ui32CompMask & (instr->asOperands[0].ui32CompMask - 1)) != 0)) ? 2 : 1;
						string expr;
						for (int p = 0; p < pairs; ++p)
						{
							if (p) expr += ", ";
							expr += "(" + readDoublePair(instr->asOperands[1], op2, p) + " " + cmpOp + " " + readDoublePair(instr->asOperands[2], op3, p) + ") ? ~0u : 0u";
						}
						if (pairs > 1) expr = "uint2(" + expr + ")";
						sprintf(buffer, "  %s = asfloat(%s);\n", writeTarget(op1), expr.c_str());
						appendOutput(buffer);
						break;
					}

					case OPCODE_DTOF:
					case OPCODE_DTOI:
					case OPCODE_DTOU:
					{
						remapTarget(op1);
						removeBoolean(op1);
						const uint32_t mask = instr->asOperands[0].eSelMode == OPERAND_4_COMPONENT_MASK_MODE
							? instr->asOperands[0].ui32CompMask : 1u;
						int count = 0;
						for (int b = 0; b < 4; ++b) if (mask & (1u << b)) ++count;
						string expr;
						for (int p = 0; p < count; ++p)
						{
							if (p) expr += ", ";
							string d = readDoublePair(instr->asOperands[1], op2, p);
							if (instr->eOpcode == OPCODE_DTOF) expr += "(float)(" + d + ")";
							else if (instr->eOpcode == OPCODE_DTOI) expr += "(int)(" + d + ")";
							else expr += "(uint)(" + d + ")";
						}
						if (instr->eOpcode == OPCODE_DTOF)
						{
							if (count > 1) expr = "float" + to_string(count) + "(" + expr + ")";
							if (instr->bSaturate) expr = "saturate(" + expr + ")";
							sprintf(buffer, "  %s = %s;\n", writeTarget(op1), expr.c_str());
						}
						else
						{
							const string prefix = instr->eOpcode == OPCODE_DTOI ? "int" : "uint";
							if (count > 1) expr = prefix + to_string(count) + "(" + expr + ")";
							sprintf(buffer, "  %s = asfloatbits(%s);\n", writeTarget(op1), expr.c_str());
						}
						appendOutput(buffer);
						break;
					}

					case OPCODE_FTOD:
					case OPCODE_ITOD:
					case OPCODE_UTOD:
					{
						remapTarget(op1);
						removeBoolean(op1);
						const int pairs = doublePairCount(instr->asOperands[0]);
						static const char *srcMasks[2] = { ".x", ".y" };
						const bool isInt = instr->eOpcode == OPCODE_ITOD;
						const bool isUint = instr->eOpcode == OPCODE_UTOD;
						vector<string> exprs;
						for (int p = 0; p < pairs; ++p)
						{
							const int slot = doubleDstPairSlot(instr->asOperands[0], p);
							strcpy_s(op12, op2);
							applySwizzle(srcMasks[slot], fixImm(op12, instr->asOperands[1], isInt || isUint), isInt || isUint);
							string srcVal = isInt ? ci(convertToInt(op12)) : isUint ? ci(convertToUInt(op12)) : ci(op12);
							exprs.push_back("(double)(" + srcVal + ")");
						}
						writeDoublePairs(op1, instr->asOperands[0], exprs);
						break;
					}

					case OPCODE_SAMPLE_CL_S:
					case OPCODE_SAMPLE_B_CL_S:
					case OPCODE_SAMPLE_D_CL_S:
					case OPCODE_SAMPLE_L_S:
					case OPCODE_SAMPLE_C_CL_S:
					case OPCODE_SAMPLE_C_LZ_S:
					{
						remapTarget(op1);
						remapTarget(op2);
						int texture = instr->asOperands[3].ui32RegisterNumber;
						int sampler = instr->asOperands[4].ui32RegisterNumber;
						const string &type = mTextureType[texture];
						bool compare = instr->eOpcode == OPCODE_SAMPLE_C_CL_S || instr->eOpcode == OPCODE_SAMPLE_C_LZ_S;
						string args = (compare ? mSamplerComparisonNames : mSamplerNames)[sampler];
						args += ", " + textureOperand(op3, instr->asOperands[2], textureMask(type));
						string method = "Sample";
						switch (instr->eOpcode)
						{
							case OPCODE_SAMPLE_L_S: method = "SampleLevel"; break;
							case OPCODE_SAMPLE_B_CL_S: method = "SampleBias"; break;
							case OPCODE_SAMPLE_D_CL_S: method = "SampleGrad"; break;
							case OPCODE_SAMPLE_C_CL_S: method = "SampleCmp"; break;
							case OPCODE_SAMPLE_C_LZ_S: method = "SampleCmpLevelZero"; break;
						}
						if (instr->eOpcode == OPCODE_SAMPLE_L_S)
						{
							args += ", " + textureOperand(op6, instr->asOperands[5], ".x");
							args += instr->bAddressOffset ? textureOffset(*instr, type) : (", " + defaultTexOffset(type));
						}
						else if (instr->eOpcode == OPCODE_SAMPLE_C_LZ_S)
						{
							args += ", " + textureOperand(op6, instr->asOperands[5], ".x");
							args += instr->bAddressOffset ? textureOffset(*instr, type) : (", " + defaultTexOffset(type));
						}
						else if (instr->eOpcode == OPCODE_SAMPLE_CL_S)
						{
							args += instr->bAddressOffset ? textureOffset(*instr, type) : (", " + defaultTexOffset(type));
							args += ", " + textureOperand(op6, instr->asOperands[5], ".x");
						}
						else if (instr->eOpcode == OPCODE_SAMPLE_B_CL_S)
						{
							args += ", " + textureOperand(op6, instr->asOperands[5], ".x");
							args += instr->bAddressOffset ? textureOffset(*instr, type) : (", " + defaultTexOffset(type));
							args += ", " + textureOperand(op7, instr->asOperands[6], ".x");
						}
						else if (instr->eOpcode == OPCODE_SAMPLE_C_CL_S)
						{
							args += ", " + textureOperand(op6, instr->asOperands[5], ".x");
							args += instr->bAddressOffset ? textureOffset(*instr, type) : (", " + defaultTexOffset(type));
							args += ", " + textureOperand(op7, instr->asOperands[6], ".x");
						}
						else if (instr->eOpcode == OPCODE_SAMPLE_D_CL_S)
						{
							string mask = textureMask(type, false, true);
							args += ", " + textureOperand(op6, instr->asOperands[5], mask);
							args += ", " + textureOperand(op7, instr->asOperands[6], mask);
							args += instr->bAddressOffset ? textureOffset(*instr, type) : (", " + defaultTexOffset(type));
							args += ", " + textureOperand(op8, instr->asOperands[7], ".x");
						}
						args += ", _status";
						appendOutput("  {\n");
						appendOutput("  uint _status = 0;\n");
						writeTextureResult(*instr, mTextureNames[texture] + "." + method + "(" + args + ")" + resourceSwizzle(op4), integerTexture(type));
						if (strcmp(op2, "null") != 0)
						{
							sprintf(buffer, "  %s = asfloatbits(_status);\n", writeTarget(op2));
							appendOutput(buffer);
							removeBoolean(op2);
						}
						appendOutput("  }\n");
						break;
					}

					case OPCODE_GATHER4_S:
					case OPCODE_GATHER4_C_S:
					case OPCODE_GATHER4_PO_S:
					case OPCODE_GATHER4_PO_C_S:
					{
						remapTarget(op1);
						remapTarget(op2);
						bool offset = instr->eOpcode == OPCODE_GATHER4_PO_S || instr->eOpcode == OPCODE_GATHER4_PO_C_S;
						bool compare = instr->eOpcode == OPCODE_GATHER4_C_S || instr->eOpcode == OPCODE_GATHER4_PO_C_S;
						int texture = instr->asOperands[offset ? 4 : 3].ui32RegisterNumber;
						int sampler = instr->asOperands[offset ? 5 : 4].ui32RegisterNumber;
						const string &type = mTextureType[texture];
						string method = compare ? "GatherCmp" : "Gather";
						const char *channel = strrchr(offset ? op6 : op5, '.');
						if (channel && channel[1] == 'y') method += "Green";
						if (channel && channel[1] == 'z') method += "Blue";
						if (channel && channel[1] == 'w') method += "Alpha";
						string args = (compare ? mSamplerComparisonNames : mSamplerNames)[sampler];
						args += ", " + textureOperand(op3, instr->asOperands[2], textureMask(type));
						if (compare)
							args += ", " + textureOperand(offset ? op7 : op6, instr->asOperands[offset ? 6 : 5], ".x");
						if (offset)
							args += ", " + textureOperand(op4, instr->asOperands[3], ".xy", true);
						else
							args += instr->bAddressOffset ? textureOffset(*instr, type) : (", " + defaultTexOffset(type));
						args += ", _status";
						appendOutput("  {\n");
						appendOutput("  uint _status = 0;\n");
						writeTextureResult(*instr, mTextureNames[texture] + "." + method + "(" + args + ")" + resourceSwizzle(offset ? op5 : op4), integerTexture(type));
						if (strcmp(op2, "null") != 0)
						{
							sprintf(buffer, "  %s = asfloatbits(_status);\n", writeTarget(op2));
							appendOutput(buffer);
							removeBoolean(op2);
						}
						appendOutput("  }\n");
						break;
					}

					case OPCODE_LD_S:
					case OPCODE_LD_MS_S:
					case OPCODE_LD_UAV_TYPED_S:
					{
						remapTarget(op1);
						remapTarget(op2);
						bool uav = instr->eOpcode == OPCODE_LD_UAV_TYPED_S;
						int slot = instr->asOperands[3].ui32RegisterNumber;
						const string &type = (uav ? mUAVType : mTextureType)[slot];
						const string &name = (uav ? mUAVNames : mTextureNames)[slot];
						string args = textureOperand(op3, instr->asOperands[2], textureMask(type, !uav), true);
						if (instr->eOpcode == OPCODE_LD_MS_S)
							args += ", " + textureOperand(op5, instr->asOperands[4], ".x", true);
						if (!uav)
							args += instr->bAddressOffset ? textureOffset(*instr, type) : (", " + defaultTexOffset(type));
						args += ", _status";
						appendOutput("  {\n");
						appendOutput("  uint _status = 0;\n");
						writeTextureResult(*instr, name + ".Load(" + args + ")" + resourceSwizzle(op4), integerTexture(type));
						if (strcmp(op2, "null") != 0)
						{
							sprintf(buffer, "  %s = asfloatbits(_status);\n", writeTarget(op2));
							appendOutput(buffer);
							removeBoolean(op2);
						}
						appendOutput("  }\n");
						break;
					}

					case OPCODE_LD_RAW_S:
					{
						remapTarget(op1);
						remapTarget(op2);
						int slot = instr->asOperands[3].ui32RegisterNumber;
						const string &name = (op4[0] == 'u' ? mUAVNames : mTextureNames)[slot];
						string address = textureOperand(op3, instr->asOperands[2], ".x", true);
						appendOutput("  {\n");
						appendOutput("  uint _status = 0;\n");
						if (strcmp(op1, "null") == 0)
						{
							appendOutput(("  " + name + ".Load(" + address + ", _status);\n").c_str());
						}
						else
						{
							string mask = resourceSwizzle(op4);
							int width = mask.find('w') != string::npos ? 4 : mask.find('z') != string::npos ? 3 : mask.find('y') != string::npos ? 2 : 1;
							string suffix = width > 1 ? to_string(width) : "";
							writeTextureResult(*instr, name + ".Load" + suffix + "(" + address + ", _status)" + mask, true);
						}
						if (strcmp(op2, "null") != 0)
						{
							sprintf(buffer, "  %s = asfloatbits(_status);\n", writeTarget(op2));
							appendOutput(buffer);
							removeBoolean(op2);
						}
						appendOutput("  }\n");
						break;
					}

					case OPCODE_LD_STRUCTURED_S:
					{
						remapTarget(op1);
						remapTarget(op2);
						char *idx = op3, *off = op4, *reg = op5;
						Operand dst0 = instr->asOperands[0];
						Operand res = instr->asOperands[4];
						ResourceGroup group = reg[0] == 'u' ? RGROUP_UAV : RGROUP_TEXTURE;
						applySwizzle(".x", fixImm(idx, instr->asOperands[2], true), true);
						applySwizzle(".x", fixImm(off, instr->asOperands[3], true), true);
						convertToInt(idx);
						convertToInt(off);
						const string idxExpr = ci(idx);
						const string offExpr = ci(off);
						const string &name = (group == RGROUP_UAV ? mUAVNames : mTextureNames).at(res.ui32RegisterNumber);
						const string &resType = (group == RGROUP_UAV ? mUAVType : mTextureType).at(res.ui32RegisterNumber);
						size_t lt = resType.find('<'), gt = resType.rfind('>');
						string elemType = (lt != string::npos && gt > lt) ? resType.substr(lt + 1, gt - lt - 1) : "uint";
						ResourceBinding *bindInfo = nullptr;
						ConstantBuffer *layout = nullptr;
						bool reflected = false;
						if (GetResourceFromBindingPoint(group, res.ui32RegisterNumber, shader->sInfo, &bindInfo))
						{
							GetConstantBufferFromBindingPoint(group, bindInfo->ui32BindPoint, shader->sInfo, &layout);
							reflected = layout && !layout->asVars.empty();
						}
						int swiz_offsets[4] = { 0, 4, 8, 12 };
						for (int component = 0; component < 4; ++component)
							swiz_offsets[component] = static_cast<int>(res.aui32Swizzle[component]) * 4;
						appendOutput("  {\n");
						appendOutput("  uint _status = 0;\n");
						appendOutput(("  " + elemType + " _sval = " + name + ".Load(" + idxExpr + ", _status);\n").c_str());
						if (strcmp(op1, "null") != 0)
						{
							string value;
							int count = 0;
							if (reflected)
							{
								unsigned int base = 0;
								sscanf_s(offExpr.c_str(), "%u", &base);
								for (int component = 0; component < 4; ++component)
								{
									if (!(dst0.ui32CompMask & (1 << component))) continue;
									ShaderVarType *var = &layout->asVars[0].sType;
									uint32_t offset = base + swiz_offsets[component];
									uint32_t swiz = (offset % 16) / 4;
									int32_t vidx = -1, rebase = -1;
									if (var->Class == SVC_STRUCT)
										GetShaderVarFromOffset(offset / 16, &swiz, layout, &var, &vidx, &rebase);
									string lane = "_sval" + structuredMember(var, offset);
									if (var->Type == SVT_UINT || var->Type == SVT_INT)
										lane = "asfloatbits(" + lane + ")";
									if (count++) value += ", ";
									value += lane;
								}
							}
							else
							{
								for (int component = 0; component < 4; ++component)
								{
									if (!(dst0.ui32CompMask & (1 << component))) continue;
									if (count++) value += ", ";
									value += "asfloatbits(_sval.val[(" + offExpr + " + " + to_string(swiz_offsets[component]) + ") / 4])";
								}
							}
							if (count > 1) value = "float" + to_string(count) + "(" + value + ")";
							if (count > 0)
							{
								appendOutput(("  " + string(writeTarget(op1)) + " = " + value + ";\n").c_str());
								removeBoolean(op1);
							}
						}
						if (strcmp(op2, "null") != 0)
						{
							sprintf(buffer, "  %s = asfloatbits(_status);\n", writeTarget(op2));
							appendOutput(buffer);
							removeBoolean(op2);
						}
						appendOutput("  }\n");
						break;
					}

					case OPCODE_DISCARD:
					{
						string test;
						if (mPendingCmpInst == iNr && !mPendingCmp.empty())
						{
							test = instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ("!(" + mPendingCmp + ")") : mPendingCmp;
							mPendingCmp.clear();
							mPendingCmpInst = SIZE_MAX;
						}
						else
						{
							applySwizzle(".x", op1);
							test = "asuint(" + ci(op1) + (instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ") == 0" : ") != 0");
						}
						sprintf(buffer, "  if (%s) discard;\n", test.c_str());
						appendOutput(buffer);
						break;
					}

						// The GetDimensions can also see a 4 parameter version in the immediate case. 
						// https://msdn.microsoft.com/en-us/library/windows/desktop/hh447214(v=vs.85).aspx
						//
						// resinfo[_uint|_rcpFloat] dest[.mask], srcMipLevel.select_component, srcResource[.swizzle]
						// In different variants based on input texture, becomes:
						// void Object.GetDimensions(UINT MipLevel, typeX Width, typeX Height, typeX Elements, typeX Depth, typeX NumberOfLevels, typeX NumberOfSamples);
						// 
						// We only see the immediate version l(0) in use, like:
						//
						//  resinfo_indexable(texture2d)(uint, uint, uint, uint)_uint r2.zw, l(0), t5.zwxy  
						//   Becomes 2 param version:   SectorAtlasTexture_UINT_TextureObject.GetDimensions(r2.z, r2.w);
						//
						//  resinfo_indexable(texture2dms)(float, float, float, float)_uint r0.xy, l(0), t0.xyzw 
						//   Becomes 3 param version:   DepthVPSampler_TextureObject.GetDimensions(r0.x, r0.y, bitmask.x);
						// 
						//  resinfo_indexable(texture2darray)(float, float, float, float) r0.xy, l(0), t0.xyzw
						//
						// So, we'll only handle that immediate for now, and generate syntax errors if we see any other variant.
						// We don't want to knowingly generate code that compiles, but has errors.  Includes _rcpFloat as unknown.
						//
						// This also added new ResInfo parsing that was not in our older BinaryCompiler.
						//
						// bindInfo is zeroed out, and GetResourceFromBindingPoint fails when the headers have been stripped.
						// With no reflection information, we are left with only the text.
					case OPCODE_RESINFO:
					case OPCODE_SAMPLE_INFO:
					case OPCODE_BUFINFO:
					{
						remapTarget(op1);
						bool samples = instr->eOpcode == OPCODE_SAMPLE_INFO;
						bool bufferInfo = instr->eOpcode == OPCODE_BUFINFO;
						bool resInfo = instr->eOpcode == OPCODE_RESINFO;
						bool integer = bufferInfo || (samples ? strstr(statement, "_uint") != nullptr : instr->eResInfoReturnType == RESINFO_INSTRUCTION_RETURN_UINT);
						if (samples && !strncmp(op2, "rasterizer", 10))
						{
							writeTextureResult(*instr, integer ? "GetRenderTargetSampleCount()" : "(float)GetRenderTargetSampleCount()", integer);
							break;
						}

						// In the case where the reflection information has been stripped from the headers,
						// we are left with only the text line itself.  Try to parse the text for variants
						// we know, and add them to the bindInfo.
						//
						// e.g. from Batman and Witcher3:
						//  resinfo_indexable(texture2d)(float,float,float,float)_uint r1.yw, l(0), t3.zxwy
						char *resource = resInfo ? op3 : op2;
						bool uav = resource[0] == 'u';
						int slot = instr->asOperands[resInfo ? 2 : 1].ui32RegisterNumber;
						const string &name = (uav ? mUAVNames : mTextureNames)[slot];
						const string &type = (uav ? mUAVType : mTextureType)[slot];
						if (name.empty() || type.empty())
						{
							// Completely new variant, write out the reminder.
							//logDecompileError("Unknown _resinfo variant: " + line);
							logDecompileError("Missing binding for GetDimensions: " + string(resource));
							break;
						}

						// We only presently handle the float and _uint return types, and the const 0 mode. 
						// And the texture2d and textures2dms types. That's all we've seen so far.
						// This same output sequence is used for both a normal parse case, and the stripped header case.
						// Resolve the mip operand and dimension count from the declaration in both cases.
						bool ms = type.find("Texture2DMS") != string::npos;
						bool array = type.find("Array") != string::npos;
						int dimensions = type.find("TextureCube") != string::npos ? 2 : textureDimensions(type);
						int count = dimensions + (array ? 1 : 0);
						if (bufferInfo && type.find("StructuredBuffer") != string::npos)
							count = 2;

						//string out1, out2, out3;

						// return results into uint variables forces compiler to generate _uint variant.
						//if (returnType == RESINFO_INSTRUCTION_RETURN_UINT)
						//{
						//	out1 = "dst0.x";
						//	out2 = "dst0.y";
						//	out3 = "dst0.w";
						//}
						//else
						//{
						//	out1 = ci(GetSuffix(op1, 0));
						//	out2 = ci(GetSuffix(op1, 1));
						//	out3 = "fDst0.x";
						//}
						bool mip = resInfo && !ms && !uav;
						string args = mip ? textureOperand(op2, instr->asOperands[1], ".x", true) + ", " : "";
						string dest = integer ? "_dimsU" : "_dimsF";
						appendOutput("  {\n");
						appendOutput(("  " + string(integer ? "uint4 " : "float4 ") + dest + " = 0;\n").c_str());
						args += dest + ".x";
						if (count >= 2) args += ", " + dest + ".y";
						if (count >= 3) args += ", " + dest + ".z";
						if (mip || ms) args += ", " + dest + ".w";
						appendOutput(("  " + name + ".GetDimensions(" + args + ");\n").c_str());
						if (resInfo && instr->eResInfoReturnType == RESINFO_INSTRUCTION_RETURN_RCPFLOAT)
						{
							string coords = dest + componentMask(dimensions);
							appendOutput(("  " + coords + " = rcp(" + coords + ");\n").c_str());
						}

						// For the output, we saw a r3.xyzw which makes no sense for this instruction.
						// Not sure this is fully correct, but the goal here is to apply the swizzle from the op3, which is the texture
						// register, as the pieces that are valid to copy to the op1 output.
						// The op3 texture swizzle can determine which components to use, and what order.
						// The op1 output determines which ones are valid for output.
						writeTextureResult(*instr, dest + (samples ? ".w" : resourceSwizzle(resource)), integer);
						appendOutput("  }\n");
						break;
					}

					case OPCODE_EVAL_SAMPLE_INDEX:
						remapTarget(op1);
						applySwizzle(op1, op2);
						applySwizzle(".x", fixImm(op3, instr->asOperands[2], true), true);
						convertToInt(op3);
						sprintf(buffer, "  %s = EvaluateAttributeAtSample(%s, %s);\n", writeTarget(op1), op2, ci(op3).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					case OPCODE_EVAL_CENTROID:
						remapTarget(op1);
						applySwizzle(op1, op2);
						sprintf(buffer, "  %s = EvaluateAttributeCentroid(%s);\n", writeTarget(op1), op2);
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					case OPCODE_EVAL_SNAPPED:
						remapTarget(op1);
						applySwizzle(op1, op2);
						applySwizzle(".xy", fixImm(op3, instr->asOperands[2], true), true);
						convertToInt(op3);
						sprintf(buffer, "  %s = EvaluateAttributeSnapped(%s, %s);\n", writeTarget(op1), op2, ci(op3).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;

					case OPCODE_DERIV_RTX_COARSE:
					case OPCODE_DERIV_RTX_FINE:
					case OPCODE_DERIV_RTY_COARSE:
					case OPCODE_DERIV_RTY_FINE:
					case OPCODE_DERIV_RTX:
					case OPCODE_DERIV_RTY:
					{
						remapTarget(op1);
						applySwizzle(op1, fixImm(op2, instr->asOperands[1]));
						const char *fn = "ddx";
						switch (instr->eOpcode)
						{
							case OPCODE_DERIV_RTX_COARSE: fn = "ddx_coarse"; break;
							case OPCODE_DERIV_RTX_FINE: fn = "ddx_fine"; break;
							case OPCODE_DERIV_RTY_COARSE: fn = "ddy_coarse"; break;
							case OPCODE_DERIV_RTY_FINE: fn = "ddy_fine"; break;
							case OPCODE_DERIV_RTX: fn = "ddx"; break;
							case OPCODE_DERIV_RTY: fn = "ddy"; break;
							default: break;
						}
						const string expr = string(fn) + "(" + mpF(op2, instr->asOperands[1], swizCount(op1)) + ")";
						sprintf(buffer, "  %s = %s;\n", writeTarget(op1), (instr->bSaturate ? "saturate(" + expr + ")" : expr).c_str());
						appendOutput(buffer);
						removeBoolean(op1);
						break;
					}

					case OPCODE_ABORT:
						appendOutput(shader->eShaderType == PIXEL_SHADER ? "  discard;\n" : "  /* abort */\n");
						break;

					case OPCODE_DEBUG_BREAK:
						appendOutput("  /* debugbreak */\n");
						break;

					case OPCODE_LABEL:
						if (instr->ui32NumOperands >= 1 && instr->asOperands[0].eType == OPERAND_TYPE_FUNCTION_BODY)
						{
							if (!mInFuncBody && !mInSubroutine)
							{
								const char *closeMain = "}\n";
								mOutput.insert(mOutput.end(), closeMain, closeMain + 2);
								mMainClosed = true;
							}
							mInFuncBody = true;
							mInSubroutine = true;
							mCurrentFbId = instr->asOperands[0].ui32RegisterNumber;
							mFuncBodyCode[mCurrentFbId].clear();
						}
						else
						{
							if (mInFuncBody)
							{
								mInFuncBody = false;
								mOutput.push_back('\n');
							}
							else
							{
								const char *closeSub = "}\n\n";
								mOutput.insert(mOutput.end(), closeSub, closeSub + 3);
							}
							mInSubroutine = true;
							mMainClosed = false;
							const string hdr = "void _sub_l" + to_string(instr->asOperands[0].ui32RegisterNumber) + "()\n{\n";
							mOutput.insert(mOutput.end(), hdr.begin(), hdr.end());
						}
						break;

					case OPCODE_CALL:
						appendOutput(("  _sub_l" + to_string(instr->asOperands[0].ui32RegisterNumber) + "();\n").c_str());
						break;

					case OPCODE_CALLC:
					{
						remapTarget(op1);
						string test;
						if (mPendingCmpInst == iNr && !mPendingCmp.empty())
						{
							test = instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ("!(" + mPendingCmp + ")") : mPendingCmp;
							mPendingCmp.clear();
							mPendingCmpInst = SIZE_MAX;
						}
						else
						{
							applySwizzle(".x", op1);
							test = "asuint(" + ci(op1) + (instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ") == 0" : ") != 0");
						}
						appendOutput(("  if (" + test + ") _sub_l" + to_string(instr->asOperands[1].ui32RegisterNumber) + "();\n").c_str());
						break;
					}

					case OPCODE_INTERFACE_CALL:
					{
						const uint32_t fpId = instr->asOperands[0].aui32ArraySizes[0];
						const uint32_t methodIdx = instr->ui32FuncIndexWithinInterface;
						auto fpIt = shader->funcPointer.find(static_cast<int>(fpId));
						const uint32_t arrSize = (fpIt != shader->funcPointer.end()) ? fpIt->second.ui32ArraySize : 1u;
						if (arrSize <= 1u)
						{
							appendOutput(("  fp" + to_string(fpId) + ".m" + to_string(methodIdx) + "();\n").c_str());
						}
						else
						{
							string src = op1;
							size_t open = src.find('[');
							size_t close = src.find(']', open == string::npos ? 0 : open + 1);
							string idxExpr = "0";
							if (open != string::npos && close != string::npos && close > open + 1)
							{
								string inner = src.substr(open + 1, close - open - 1);
								int offset = 0;
								char regAndSwiz[opcodeSize];
								if (sscanf_s(inner.c_str(), "%d", &offset) == 1)
								{
									idxExpr = to_string(offset);
								}
								else if (sscanf_s(inner.c_str(), "%[^+]+%d", regAndSwiz, UCOUNTOF(regAndSwiz), &offset) >= 1)
								{
									idxExpr = ci("asint(" + string(regAndSwiz) + ")") + (offset ? " + " + to_string(offset) : "");
								}
							}
							appendOutput(("  fp" + to_string(fpId) + "[" + idxExpr + "].m" + to_string(methodIdx) + "();\n").c_str());
						}
						break;
					}

					case OPCODE_RET:
						if (mInHullPatchFunc)
						{
							if (iNr + 1 < inst_count)
							{
								if (mHullPhaseInstanced)
									appendOutput("  continue;\n");
								else if (hullPhaseDoWhile)
									appendOutput("  break;\n");
							}
						}
						else if (!isHull && iNr + 1 < inst_count && (*instructions)[iNr + 1].eOpcode != OPCODE_LABEL)
							appendOutput("  return;\n");
						break;

						// Missing opcode needed for WatchDogs. Used as "retc_nz r0.x"
					case OPCODE_RETC:
					{
						string test;
						if (mPendingCmpInst == iNr && !mPendingCmp.empty())
						{
							test = instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ("!(" + mPendingCmp + ")") : mPendingCmp;
							mPendingCmp.clear();
							mPendingCmpInst = SIZE_MAX;
						}
						else
						{
							applySwizzle(".x", op1);
							test = "asuint(" + ci(op1) + (instr->eBooleanTestType == INSTRUCTION_TEST_ZERO ? ") == 0" : ") != 0");
						}
						if (isHull && !mInHullPatchFunc)
						{
							appendOutput(("  if (" + test + ")\n" + mOutputAssignments).c_str());
						}
						else if (isHull && mInHullPatchFunc)
						{
							appendOutput((mHullPhaseInstanced ? "  if (" + test + ") continue;\n" : "  if (" + test + ") break;\n").c_str());
						}
						else if (!mInSubroutine && !mOutputAssignments.empty() && shader->eShaderType != GEOMETRY_SHADER)
						{
							appendOutput(("  if (" + test + ") {\n" + mOutputAssignments + "    return;\n  }\n").c_str());
						}
						else
						{
							sprintf(buffer, "  if (%s) return;\n", test.c_str());
							appendOutput(buffer);
						}
						break;
					}

						// FarCry4 GeometryShader
					case OPCODE_EMIT:
					case OPCODE_EMIT_STREAM:
					case OPCODE_EMITTHENCUT:
					case OPCODE_EMITTHENCUT_STREAM:
					{
						uint32_t streamIdx = (instr->eOpcode == OPCODE_EMIT_STREAM || instr->eOpcode == OPCODE_EMITTHENCUT_STREAM)
							? instr->asOperands[0].ui32RegisterNumber : 0u;
						auto assignIt = mStreamOutputAssignments.find(streamIdx);
						if (assignIt != mStreamOutputAssignments.end())
							appendOutput(assignIt->second.c_str());
						else
							appendOutput(mOutputAssignments.c_str());
						string streamVar = "m" + to_string(streamIdx);
						string vertVar = mMultiStreamGS ? ("vertex" + to_string(streamIdx)) : "vertex";
						appendOutput(("  " + streamVar + ".Append(" + vertVar + ");\n").c_str());
						if (instr->eOpcode == OPCODE_EMIT || instr->eOpcode == OPCODE_EMIT_STREAM)
							break;
						appendOutput(("  " + streamVar + ".RestartStrip();\n").c_str());
						break;
					}
					case OPCODE_CUT:
					case OPCODE_CUT_STREAM:
					{
						uint32_t streamIdx = (instr->eOpcode == OPCODE_CUT_STREAM)
							? instr->asOperands[0].ui32RegisterNumber : 0u;
						appendOutput(("  m" + to_string(streamIdx) + ".RestartStrip();\n").c_str());
						break;
					}

					case OPCODE_NOP:
						// Used in MGSV:TPP, perhaps an artefact of having debug
						// info enabled in the shaders?
						break;

					default:
						logDecompileError("Unknown statement: " + string(statement));
						return;
				}
				iNr++;
			}

			NextLine(c, pos, size);
			mLastStatement = instr;
		}

		if (iNr != inst_count && !(shader->dx9Shader && iNr + 1 == inst_count && (*instructions)[iNr].eOpcode == OPCODE_RET))
			logDecompileError("Disassembly ended before all instructions were translated");

		if (isHull)
		{
			if (inSubPhase)
			{
				if (mHullPhaseInstanced)
				{
					appendOutput("  }\n");
					appendOutput("  }\n");
					mHullPhaseInstanced = false;
				}
				else
				{
					appendOutput(hullPhaseDoWhile ? "  } while (false);\n" : "  }\n");
				}
			}
			if (!mInHullPatchFunc)
			{
				if (!ctrlReturned && !mOutputAssignments.empty()) appendOutput(mOutputAssignments.c_str());
				appendOutput(("}\n\n" + mHullPatchFuncHeader).c_str());
				mInHullPatchFunc = true;
			}
			appendOutput(mHullPatchFuncFooter.c_str());
		}

		if (mHasInterfaces)
		{
			mInFuncBody = false;
			string ifaceDecls;
			for (const auto &fpEntry : shader->funcPointer)
			{
				const int fpId = fpEntry.first;
				const auto &fp = fpEntry.second;
				ifaceDecls += "interface IFp" + to_string(fpId) + "\n{\n";
				for (uint32_t m = 0; m < fp.ui32NumBodiesPerTable; ++m)
					ifaceDecls += "  void m" + to_string(m) + "();\n";
				ifaceDecls += "};\n\n";
			}
			for (const auto &fpEntry : shader->funcPointer)
			{
				const int fpId = fpEntry.first;
				const auto &fp = fpEntry.second;
				for (const auto &ftPair : fp.aui32FuncTables)
				{
					const uint32_t ftId = ftPair.second;
					int stride = 0;
					if (shader->sInfo && shader->sInfo->psClassTypes)
					{
						auto tIt = shader->sInfo->aui32TableIDToTypeID.find(ftId);
						if (tIt != shader->sInfo->aui32TableIDToTypeID.end() && tIt->second < shader->sInfo->ui32NumClassTypes)
							stride = max(stride, static_cast<int>(shader->sInfo->psClassTypes[tIt->second].ui16ConstBufStride));
					}
					auto ftIt = shader->funcTable.find(static_cast<int>(ftId));
					if (ftIt != shader->funcTable.end())
					{
						for (const auto &fbPair : ftIt->second.aui32FuncBodies)
							stride = max(stride, mFuncBodyMaxThisCb[fbPair.second]);
					}
					ifaceDecls += "class CFt" + to_string(ftId) + " : IFp" + to_string(fpId) + "\n{\n";
					if (stride > 0)
						ifaceDecls += "  float4 _this_cb[" + to_string(stride) + "];\n";
					for (uint32_t m = 0; m < fp.ui32NumBodiesPerTable; ++m)
					{
						ifaceDecls += "  void m" + to_string(m) + "()\n  {\n";
						if (ftIt != shader->funcTable.end())
						{
							auto fbIt = ftIt->second.aui32FuncBodies.find(static_cast<int>(m));
							if (fbIt != ftIt->second.aui32FuncBodies.end())
							{
								auto codeIt = mFuncBodyCode.find(fbIt->second);
								if (codeIt != mFuncBodyCode.end())
									ifaceDecls += codeIt->second;
							}
						}
						ifaceDecls += "  }\n";
					}
					ifaceDecls += "};\n\n";
				}
			}
			for (const auto &fpEntry : shader->funcPointer)
			{
				const int fpId = fpEntry.first;
				const auto &fp = fpEntry.second;
				ifaceDecls += "IFp" + to_string(fpId) + " fp" + to_string(fpId);
				if (fp.ui32ArraySize > 1u)
					ifaceDecls += "[" + to_string(fp.ui32ArraySize) + "]";
				ifaceDecls += ";\n";
			}
			ifaceDecls += "\n";
			mOutput.insert(mOutput.begin() + (mCodeStartPos - mSubroutineDeclBackOffset), ifaceDecls.begin(), ifaceDecls.end());
			mCodeStartPos += ifaceDecls.size();
		}

		// Moved this out of Opcode_ret, because it's possible to have more than one ret
		// in a shader.  This is the last of a given shader, which seems more correct.
		// This fixes the double injection of "injectedScreenPos : SV_Position"
		if (!shader->dx9Shader)
			WritePatches();
	}

	void ParseCodeOnlyShaderType(Shader *shader, const char *c, size_t size)
	{
		mOutputRegisterValues.clear();
		mBooleanRegisters.clear();
		mCodeStartPos = mOutput.size();

		size_t pos = 0;
		while (pos < size)
		{
			// Ignore comments.
			if (!strncmp(c + pos, "//", 2))
			{
				NextLine(c, pos, size);
				continue;
			}
			// Read statement.
			if (ReadStatement(c + pos) < 1)
			{
				logDecompileError("Error parsing statement: " + string(c + pos, min(size - pos, size_t(80))));
				return;
			}
			if (!strncmp(statement, "vs_", 3) ||
				(!strncmp(statement, "hs_", 3) && isdigit((unsigned char)statement[3])) ||
				!strncmp(statement, "ds_", 3) ||
				!strncmp(statement, "gs_", 3) ||
				!strncmp(statement, "ps_", 3) ||
				!strncmp(statement, "cs_", 3))
			{
				mShaderType = statement;
				return;
			}

			// Next line.
			NextLine(c, pos, size);
		}
	}


	// The StereoParams are nearly always useful, but the depth buffer texture is rarely used.
	// Adding .ini declaration, since declaring it doesn't cost anything and saves typing them in later.

	void WriteAddOnDeclarations()
	{
		string declaration;

		if (G->IniParamsReg >= 0) {
			declaration +=
				"Texture1D<float4> IniParams : register(t" + std::to_string(G->IniParamsReg) + ");\n";
		}

		if (G->StereoParamsReg >= 0) {
			declaration +=
				"Texture2D<float4> StereoParams : register(t" + std::to_string(G->StereoParamsReg) + ");\n";
		}

		if (G->ZRepair_DepthBuffer)
		{
			declaration +=
				"Texture2D<float4> InjectedDepthTexture : register(t126);\n";
		}

		declaration +=
			"\n";

		mOutput.insert(mOutput.end(), declaration.c_str(), declaration.c_str() + declaration.length());
	}


};

const string DecompileBinaryHLSL(ParseParameters &params, bool &patched, std::string &shaderModel, bool &errorOccurred)
{
	Decompiler d;

	d.mCodeStartPos = 0;
	d.mOutput.reserve((std::max)(size_t(16 * 1024), params.decompiledSize));
	d.mErrorOccurred = false;
	d.mShaderType = "unknown";
	d.mPatched = false;
	d.G = params.G;

	// Decompile binary.

	// This can crash, because of unknown or unseen syntax, so we wrap it in try/catch
	// block to handle any exceptions and mark the shader as presently bad.
	// In order for this to work, the /EHa option must be enabled for code-generation
	// so that system level exceptions are caught too.
	
	// It's worth noting that some fatal exceptions will still bypass this catch,
	// like a stack corruption, stack overflow, or out of memory, and crash the game.
	// The termination handler approach does not catch those errors either.
	try
	{
		std::unique_ptr<Shader> decoded(DecodeDXBC((uint32_t*)params.bytecode));
		Shader *shader = decoded.get();
		if (!shader) return string();
		d.model51 = shader->ui32MajorVersion == 5 && shader->ui32MinorVersion == 1;
		if (!shader->dx9Shader && !params.ZeroOutput && shader->eShaderType != HULL_SHADER)
		{
			if (shader->asPhase[MAIN_PHASE].ppsInst[0].empty())
				throw runtime_error("No instructions in the main shader phase");
			d.mHasInterfaces = !shader->funcPointer.empty();
			if (d.mHasInterfaces)
				d.mHasSubroutines = true;
			for (const Instruction &inst : shader->asPhase[MAIN_PHASE].ppsInst[0])
				if (inst.eOpcode == OPCODE_LABEL) { d.mHasSubroutines = true; break; }
		}

		if (shader->dx9Shader)
		{
			d.ReadResourceBindingsDX9(params.decompiled, params.decompiledSize);
		}
		else
		{
			d.ParseStructureDefinitions(shader, params.decompiled, params.decompiledSize);
			d.ReadResourceBindings(*shader->sInfo, params.decompiled, params.decompiledSize);
			d.ResolveResourceTypes(shader);
		}

		d.ParseBufferDefinitions(shader, params.decompiled, params.decompiledSize);
		d.WriteResourceDefinitions();
		d.WriteAddOnDeclarations();
		if (!shader->dx9Shader && !params.ZeroOutput)
			d.WriteDX11Signature(shader);
		else
		{
			d.ParseInputSignature(shader, params.decompiled, params.decompiledSize);
			d.ParseOutputSignature(params.decompiled, params.decompiledSize);
		}
		if (!params.ZeroOutput)
		{
			d.ParseCode(shader, params.decompiled, params.decompiledSize);
		}
		else
		{
			d.ParseCodeOnlyShaderType(shader, params.decompiled, params.decompiledSize);
			d.WriteZeroOutputSignature(params.decompiled, params.decompiledSize);
		}
		if (!d.mMainClosed) d.mOutput.push_back('}');

		shaderModel = d.mShaderType;
		errorOccurred = d.mErrorOccurred;
		patched = d.mPatched;
		string output(d.mOutput.begin(), d.mOutput.end());
		output.erase(0, output.find_first_not_of("\r\n"));
		if (d.model51) d.RestoreBindings(output);
		// Historically the macro supplied the sign. Emit DXBC's full bit mask explicitly now.
		// Also inject the helper macro of 'cmp' to fix any boolean comparisons.
		// This is a bit of a hack, but simply adds a "-" in front of the comparison,
		// which negates the bool comparison from 1:0 to -1:0.
		//    r0.y = cmp(0 < r0.x);   becomes
		//    r0.y = -(0 < r0.x);
		// This allows us to avoid having helper routines, and needing different
		// variants for different swizzle sizes, like .xy or .xyz.

		// The definitions are added after emitting the body, only if the shader uses them.
		string helpers;
		if (output.find("cmp(") != string::npos) helpers += "#define cmp\n";
		// FXC can flush asfloat(smallInteger) to zero, even if the next operation is asuint.
		// These factors multiply to 1 modulo 2^32. FXC folds them away after range analysis.
		if (output.find("asfloatbits(") != string::npos)
			helpers += "#define asfloatbits(value) asfloat((asuint(value) * 3u) * 0xaaaaaaabu)\n";
		if (output.find("_d2u(") != string::npos)
			helpers += "uint2 _d2u(double d) { uint lo, hi; asuint(d, lo, hi); return uint2(lo, hi); }\n";
		string prefix;
		if (!d.bindingAliases.empty()) { prefix += d.bindingAliases; prefix += '\n'; }
		if (!helpers.empty()) { prefix += helpers; prefix += '\n'; }
		if (!prefix.empty())
		{
			string combined;
			combined.reserve(prefix.size() + output.size());
			combined += prefix;
			combined += output;
			return combined;
		}
		return output;
	}
	catch (const std::exception &e)
	{
		LogInfo("    Error decompiling shader: %s\n", e.what());
		errorOccurred = true;
		return string();
	}
	catch (...)
	{
		// Fatal error, but catch it and mark it as bad.
		LogInfo("   ******* Exception caught while decompiling shader ******\n");

		errorOccurred = true;
		return string();
	}
}
