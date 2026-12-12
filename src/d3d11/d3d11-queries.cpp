/*
* Copyright (c) 2014-2021, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

#include "d3d11-backend.h"

#include <nvrhi/common/containers.h>
#include <nvrhi/common/misc.h>
#include <nvrhi/utils.h>

#include <sstream>
#include <iomanip>
#include <thread>


namespace nvrhi::d3d11
{

static bool checkedCreateQuery(const D3D11_QUERY_DESC& queryDesc, const char* name, const Context& context, ID3D11Query** pQuery)
{
    const HRESULT res = context.device->CreateQuery(&queryDesc, pQuery);

    if (FAILED(res))
    {
        std::stringstream ss;
        ss << "CreateQuery call failed for " << name
           << ", HRESULT = 0x" << std::hex << std::setw(8) << res;
        context.error(ss.str());

        return false;
    }

    return true;
}

EventQueryHandle Device::createEventQuery()
{
    EventQuery *ret = new EventQuery();

    D3D11_QUERY_DESC queryDesc;
    queryDesc.Query = D3D11_QUERY_EVENT;
    queryDesc.MiscFlags = 0;

    if (!checkedCreateQuery(queryDesc, "EventQuery", m_Context, &ret->query))
    {
        delete ret;
        return nullptr;
    }

    return EventQueryHandle::Create(ret);
}

void Device::setEventQuery(IEventQuery* _query, CommandQueue queue)
{
    if (queue != CommandQueue::Graphics)
    {
        m_Context.error("D3D11 event queries require the graphics queue.");
        return;
    }
    std::lock_guard lock(m_ImmediateContextMutex);
    EventQuery* query = checked_cast<EventQuery*>(_query);

    m_Context.immediateContext->End(query->query.Get());
    query->issued = true;
    query->resolved = false;
}

bool Device::pollEventQuery(IEventQuery* _query)
{
    std::lock_guard lock(m_ImmediateContextMutex);
    EventQuery* query = checked_cast<EventQuery*>(_query);

    if (!query->issued)
        return false;
    if (query->resolved)
    {
        return true;
    }

    const HRESULT hr = m_Context.immediateContext->GetData(query->query.Get(), nullptr, 0, D3D11_ASYNC_GETDATA_DONOTFLUSH);

    if (hr == S_OK)
    {
        query->resolved = true;
        return true;
    } else {
        return false;
    }
}

void Device::waitEventQuery(IEventQuery* _query)
{
    std::lock_guard lock(m_ImmediateContextMutex);
    waitForEventQuery(checked_cast<EventQuery*>(_query));
}

bool Device::waitForEventQuery(EventQuery* query)
{
    if (!query->issued)
        return false;
    if (query->resolved)
        return true;

    HRESULT hr = m_Context.immediateContext->GetData(query->query, nullptr, 0, 0);
    while (hr == S_FALSE)
    {
        std::this_thread::yield();
        hr = m_Context.immediateContext->GetData(query->query, nullptr, 0, 0);
    }
    query->resolved = hr == S_OK;
    return query->resolved;
}

void Device::resetEventQuery(IEventQuery* _query)
{
    std::lock_guard lock(m_ImmediateContextMutex);
    EventQuery* query = checked_cast<EventQuery*>(_query);

    query->issued = false;
    query->resolved = false;
}

TimerQueryHandle Device::createTimerQuery(void)
{
    TimerQuery *ret = new TimerQuery();

    D3D11_QUERY_DESC queryDesc;

    queryDesc.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
    queryDesc.MiscFlags = 0;

    if (!checkedCreateQuery(queryDesc, "TimerQuery Disjoint", m_Context, &ret->disjoint))
    {
        delete ret;
        return nullptr;
    }

    queryDesc.Query = D3D11_QUERY_TIMESTAMP;
    queryDesc.MiscFlags = 0;

    if (!checkedCreateQuery(queryDesc, "TimerQuery Start", m_Context, &ret->start))
    {
        delete ret;
        return nullptr;
    }

    if (!checkedCreateQuery(queryDesc, "TimerQuery End", m_Context, &ret->end))
    {
        delete ret;
        return nullptr;
    }

    return TimerQueryHandle::Create(ret);
}

void CommandList::beginTimerQuery(ITimerQuery* _query)
{
    commitBarriers();
    TimerQuery* query = checked_cast<TimerQuery*>(_query);

    assert(!query->resolved);
    m_RecordingContext->Begin(query->disjoint.Get());
    m_RecordingContext->End(query->start.Get());
}

void CommandList::endTimerQuery(ITimerQuery* _query)
{
    commitBarriers();
    TimerQuery* query = checked_cast<TimerQuery*>(_query);

    assert(!query->resolved);
    m_RecordingContext->End(query->end.Get());
    m_RecordingContext->End(query->disjoint.Get());
}

bool Device::pollTimerQuery(ITimerQuery* _query)
{
    std::lock_guard lock(m_ImmediateContextMutex);
    TimerQuery* query = checked_cast<TimerQuery*>(_query);

    if (query->resolved)
    {
        return true;
    }

    const HRESULT hr = m_Context.immediateContext->GetData(query->disjoint.Get(), nullptr, 0, D3D11_ASYNC_GETDATA_DONOTFLUSH);

    return hr == S_OK;
}

float Device::getTimerQueryTime(ITimerQuery* _query)
{
    std::lock_guard lock(m_ImmediateContextMutex);
    TimerQuery* query = checked_cast<TimerQuery*>(_query);

    if (!query->resolved)
    {
        HRESULT hr;

        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjointData{};

        do {
            hr = m_Context.immediateContext->GetData(query->disjoint.Get(), &disjointData, sizeof(disjointData), 0);
        } while (hr == S_FALSE);
        if (FAILED(hr))
            return 0.f;

        query->resolved = true;

        if (disjointData.Disjoint || disjointData.Frequency == 0)
        {
            // query resolved but captured invalid timing data
            query->time = 0.f;
        } else {
            UINT64 startTime = 0, endTime = 0;
            do {
                hr = m_Context.immediateContext->GetData(query->start.Get(), &startTime, sizeof(startTime), 0);
            } while (hr == S_FALSE);
            if (FAILED(hr))
                return 0.f;

            do {
                hr = m_Context.immediateContext->GetData(query->end.Get(), &endTime, sizeof(endTime), 0);
            } while (hr == S_FALSE);
            if (FAILED(hr) || endTime < startTime)
                return 0.f;

            double delta = double(endTime - startTime);
            double frequency = double(disjointData.Frequency);
            query->time = float(delta / frequency);
        }
    }

    return query->time;
}

void Device::resetTimerQuery(ITimerQuery* _query)
{
    std::lock_guard lock(m_ImmediateContextMutex);
    TimerQuery* query = checked_cast<TimerQuery*>(_query);

    query->resolved = false;
    query->time = 0.f;
}

} // namespace nvrhi::d3d11
